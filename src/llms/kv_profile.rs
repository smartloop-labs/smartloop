//! How a model's llama.cpp memory (KV cache, sliding-window cache,
//! recurrent state) grows with context, read from its GGUF header.
//!
//! The layer rules mirror llama.cpp's hparams loading and
//! `llama_model::create_memory` for the vendored llama-cpp-sys-2.

use crate::llms::gguf_header::GgufHeader;

const LOG_TARGET: &str = "smartloop.llms.kv_profile";

/// Bytes per K/V element; the cache type is never overridden, so f16.
const KV_ELEM_BYTES: u64 = 2;

/// Bytes per recurrent-state element; llama.cpp keeps it in f32.
const RECURRENT_ELEM_BYTES: u64 = 4;

/// llama.cpp's default sliding-window layout for an architecture whose
/// header carries no pattern array: every `n_pattern`th layer is full
/// attention, the last of each group unless `dense_first`.
struct SwaDefault {
    arch: &'static str,
    n_pattern: u32,
    dense_first: bool,
    /// Window llama.cpp sets itself, ignoring the header.
    forced_window: Option<u32>,
    /// Window used when the header has none.
    default_window: Option<u32>,
}

const SWA_DEFAULTS: &[SwaDefault] = &[
    SwaDefault { arch: "gemma2", n_pattern: 2, dense_first: false, forced_window: None, default_window: Some(4096) },
    SwaDefault { arch: "gemma3", n_pattern: 6, dense_first: false, forced_window: None, default_window: None },
    SwaDefault { arch: "gemma3n", n_pattern: 5, dense_first: false, forced_window: None, default_window: None },
    SwaDefault { arch: "cohere2", n_pattern: 4, dense_first: false, forced_window: None, default_window: None },
    SwaDefault { arch: "cohere2moe", n_pattern: 4, dense_first: true, forced_window: None, default_window: None },
    SwaDefault { arch: "olmo2", n_pattern: 4, dense_first: false, forced_window: None, default_window: None },
    SwaDefault { arch: "afmoe", n_pattern: 4, dense_first: false, forced_window: None, default_window: None },
    SwaDefault { arch: "laguna", n_pattern: 4, dense_first: true, forced_window: None, default_window: None },
    SwaDefault { arch: "mellum", n_pattern: 4, dense_first: false, forced_window: None, default_window: None },
    SwaDefault { arch: "muse-glimmer", n_pattern: 4, dense_first: false, forced_window: None, default_window: None },
    SwaDefault { arch: "plamo3", n_pattern: 8, dense_first: false, forced_window: None, default_window: None },
    SwaDefault { arch: "gpt-oss", n_pattern: 2, dense_first: false, forced_window: None, default_window: None },
    SwaDefault { arch: "exaone-moe", n_pattern: 4, dense_first: false, forced_window: Some(128), default_window: None },
    SwaDefault { arch: "smallthinker", n_pattern: 4, dense_first: true, forced_window: Some(4096), default_window: None },
];

/// Hybrid architectures whose recurrent layers default to every layer
/// but each `interval`th when the header has no layer list.
const FULL_ATTENTION_INTERVAL_DEFAULTS: &[(&str, u32)] = &[("qwen35", 4), ("qwen35moe", 4), ("qwen3next", 4)];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Full attention: one KV cell per context token.
    Full,
    /// Sliding-window attention: a cache sized to the window.
    Swa,
    /// Linear attention / SSM: fixed state per sequence.
    Recurrent,
    /// Reuses another layer's cache, or is an MTP head outside the main
    /// context.
    NoKv,
}

/// Per-model memory costs that scale with context and sequences.
#[derive(Debug, Clone, PartialEq)]
pub struct KvProfile {
    pub arch: String,
    pub layers: Vec<LayerKind>,
    /// KV bytes per context token across the full-attention layers.
    pub full_bytes_per_token: u64,
    /// KV bytes per cell across the sliding-window layers.
    pub swa_bytes_per_cell: u64,
    /// Sliding window in tokens; 0 when no layer slides.
    pub n_swa: u32,
    /// Recurrent state bytes per sequence across the recurrent layers.
    pub recurrent_bytes_per_seq: u64,
    /// Widest attention head count of any layer.
    pub n_head_max: u32,
    pub n_vocab: u64,
    /// Trained context length.
    pub context_length: Option<u32>,
}

impl KvProfile {
    /// Profile the GGUF at `path`; `None` if the header is unreadable or
    /// lacks the layer count.
    pub fn from_gguf(path: &str) -> Option<Self> {
        Self::from_header(&GgufHeader::read(path)?)
    }

    pub fn from_header(h: &GgufHeader) -> Option<Self> {
        let arch = h.arch()?.to_string();
        let n_layer_all = u32::try_from(h.arch_int("block_count")?).ok().filter(|n| *n > 0)?;
        let per_layer = |suffix: &str, default: u32| -> Vec<u32> { layer_values(h, suffix, n_layer_all, default) };

        let n_embd = h.arch_int("embedding_length").unwrap_or(0) as u32;
        let n_head = per_layer("attention.head_count", 0);
        let n_head_scalar = n_head.iter().copied().max().unwrap_or(0);
        let n_head_kv = if h.arch_key("attention.head_count_kv").is_some() {
            per_layer("attention.head_count_kv", 0)
        } else {
            n_head.clone()
        };
        let head_dim_default = if n_head_scalar > 0 { n_embd / n_head_scalar } else { 0 };
        let key_len = h.arch_int("attention.key_length").map_or(head_dim_default, |v| v as u32);
        let value_len = h.arch_int("attention.value_length").map_or(key_len, |v| v as u32);
        let key_len_swa = h.arch_int("attention.key_length_swa").map_or(key_len, |v| v as u32);
        let value_len_swa = h.arch_int("attention.value_length_swa").map_or(value_len, |v| v as u32);

        let nextn = h.arch_int("nextn_predict_layers").unwrap_or(0).clamp(0, i64::from(n_layer_all)) as u32;
        let n_trunk = n_layer_all - nextn;
        let shared = h.arch_int("attention.shared_kv_layers").unwrap_or(0).clamp(0, i64::from(n_layer_all)) as u32;
        let kv_from_start = n_layer_all - shared;

        let (is_swa, n_swa) = swa_layers(h, &arch, n_layer_all, n_trunk);
        let is_recr = recurrent_layers(h, &arch, n_layer_all, n_trunk, &n_head_kv);

        let layers: Vec<LayerKind> = (0..n_layer_all as usize)
            .map(|il| {
                if il as u32 >= n_trunk || il as u32 >= kv_from_start {
                    LayerKind::NoKv
                } else if is_recr[il] {
                    LayerKind::Recurrent
                } else if is_swa[il] {
                    LayerKind::Swa
                } else {
                    LayerKind::Full
                }
            })
            .collect();

        let recurrent_per_layer = recurrent_state_elems(h);
        let mut full_bytes_per_token = 0;
        let mut swa_bytes_per_cell = 0;
        let mut recurrent_bytes_per_seq = 0;
        for (il, kind) in layers.iter().enumerate() {
            let kv_heads = u64::from(n_head_kv[il]);
            match kind {
                LayerKind::Full => {
                    full_bytes_per_token += kv_heads * u64::from(key_len + value_len) * KV_ELEM_BYTES;
                }
                LayerKind::Swa => {
                    swa_bytes_per_cell += kv_heads * u64::from(key_len_swa + value_len_swa) * KV_ELEM_BYTES;
                }
                LayerKind::Recurrent => recurrent_bytes_per_seq += recurrent_per_layer * RECURRENT_ELEM_BYTES,
                LayerKind::NoKv => {}
            }
        }

        let n_vocab = h
            .array_len("tokenizer.ggml.tokens")
            .or_else(|| h.arch_int("vocab_size").map(|v| v.max(0) as u64))
            .unwrap_or(0);
        Some(Self {
            arch,
            layers,
            full_bytes_per_token,
            swa_bytes_per_cell,
            n_swa: if swa_bytes_per_cell > 0 { n_swa } else { 0 },
            recurrent_bytes_per_seq,
            n_head_max: n_head_scalar,
            n_vocab,
            context_length: h.arch_int("context_length").and_then(|v| u32::try_from(v).ok()),
        })
    }

    pub fn count(&self, kind: LayerKind) -> usize {
        self.layers.iter().filter(|k| **k == kind).count()
    }
}

/// A per-layer key that may be stored as a scalar or an array.
fn layer_values(h: &GgufHeader, suffix: &str, n: u32, default: u32) -> Vec<u32> {
    if let Some(arr) = h.arch_int_array(suffix) {
        return (0..n as usize).map(|il| arr.get(il).map_or(default, |v| (*v).max(0) as u32)).collect();
    }
    let v = h.arch_int(suffix).map_or(default, |v| v.max(0) as u32);
    vec![v; n as usize]
}

/// Which layers slide, and the window, following `load_swa_pattern`.
fn swa_layers(h: &GgufHeader, arch: &str, n_layer_all: u32, n_trunk: u32) -> (Vec<bool>, u32) {
    let none = vec![false; n_layer_all as usize];
    let header_window = h.arch_int("attention.sliding_window").map(|v| v.max(0) as u32);

    if let Some(pattern) = h.arch_int_array("attention.sliding_window_pattern") {
        let is_swa = (0..n_layer_all as usize).map(|il| pattern.get(il).is_some_and(|v| *v != 0)).collect();
        return (is_swa, header_window.unwrap_or(0));
    }

    let Some(default) = SWA_DEFAULTS.iter().find(|d| d.arch == arch) else {
        if header_window.is_some_and(|w| w > 0) {
            tracing::warn!(
                target: LOG_TARGET,
                "{arch}: sliding window without a known layer pattern; costing every layer as full attention"
            );
        }
        return (none, 0);
    };
    let window = default.forced_window.or(header_window.filter(|w| *w > 0)).or(default.default_window).unwrap_or(0);
    if window == 0 {
        return (none, 0);
    }
    let n_pattern = h.arch_int("attention.sliding_window_pattern").map_or(default.n_pattern, |v| v.max(0) as u32);
    let is_swa = (0..n_layer_all)
        .map(|il| {
            il < n_trunk
                && (n_pattern == 0
                    || if default.dense_first { il % n_pattern != 0 } else { il % n_pattern < n_pattern - 1 })
        })
        .collect();
    (is_swa, window)
}

/// Which layers keep recurrent state instead of a KV cache.
fn recurrent_layers(h: &GgufHeader, arch: &str, n_layer_all: u32, n_trunk: u32, n_head_kv: &[u32]) -> Vec<bool> {
    let none = vec![false; n_layer_all as usize];
    if h.arch_int("ssm.state_size").is_none() {
        return none;
    }
    if let Some(list) = h.arch_int_array("attention.recurrent_layers") {
        return (0..n_layer_all as usize).map(|il| list.get(il).is_some_and(|v| *v != 0)).collect();
    }
    let interval = h
        .arch_int("full_attention_interval")
        .map(|v| v.max(0) as u32)
        .or_else(|| FULL_ATTENTION_INTERVAL_DEFAULTS.iter().find(|(a, _)| *a == arch).map(|(_, n)| *n));
    if let Some(interval) = interval.filter(|n| *n > 0) {
        return (0..n_layer_all).map(|il| il < n_trunk && (il + 1) % interval != 0).collect();
    }
    // Hybrids that list per-layer KV heads mark recurrent layers with 0;
    // a pure SSM has no attention heads at all.
    (0..n_layer_all as usize).map(|il| (il as u32) < n_trunk && n_head_kv[il] == 0).collect()
}

/// Recurrent-state elements per layer per sequence: the Mamba-style
/// conv and SSM states (`llama_hparams::n_embd_r` + `n_embd_s`).
fn recurrent_state_elems(h: &GgufHeader) -> u64 {
    let get = |suffix: &str| h.arch_int(suffix).unwrap_or(0).max(0) as u64;
    let d_conv = get("ssm.conv_kernel");
    let d_inner = get("ssm.inner_size");
    let d_state = get("ssm.state_size");
    let n_group = get("ssm.group_count");
    let conv = d_conv.saturating_sub(1) * (d_inner + 2 * n_group * d_state);
    conv + d_state * d_inner
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llms::gguf_header::test_support::{header, temp_gguf, V};

    fn profile(kvs: &[(&str, V)]) -> KvProfile {
        let file = temp_gguf(&header(kvs));
        KvProfile::from_gguf(file.path().to_str().unwrap()).unwrap()
    }

    /// Five sliding layers then one global, as in Gemma 3/4.
    fn gemma_pattern(n: usize) -> Vec<bool> {
        (0..n).map(|il| il % 6 != 5).collect()
    }

    #[test]
    fn gemma4_12b_costs_only_global_layers_per_token() {
        let pattern = gemma_pattern(48);
        let kv_heads: Vec<u32> = pattern.iter().map(|swa| if *swa { 8 } else { 1 }).collect();
        let p = profile(&[
            ("general.architecture", V::Str("gemma4")),
            ("gemma4.block_count", V::U32(48)),
            ("gemma4.context_length", V::U32(262144)),
            ("gemma4.embedding_length", V::U32(3840)),
            ("gemma4.attention.head_count", V::U32(16)),
            ("gemma4.attention.head_count_kv", V::U32s(&kv_heads)),
            ("gemma4.attention.key_length", V::U32(512)),
            ("gemma4.attention.value_length", V::U32(512)),
            ("gemma4.attention.sliding_window", V::U32(1024)),
            ("gemma4.attention.shared_kv_layers", V::U32(0)),
            ("gemma4.attention.sliding_window_pattern", V::Bools(&pattern)),
            ("gemma4.attention.key_length_swa", V::U32(256)),
            ("gemma4.attention.value_length_swa", V::U32(256)),
        ]);
        assert_eq!((p.count(LayerKind::Full), p.count(LayerKind::Swa)), (8, 40));
        assert_eq!(p.full_bytes_per_token, 8 * 1 * 1024 * 2);
        assert_eq!(p.swa_bytes_per_cell, 40 * 8 * 512 * 2);
        assert_eq!(p.n_swa, 1024);
        assert_eq!(p.recurrent_bytes_per_seq, 0);
        assert_eq!(p.context_length, Some(262144));
    }

    #[test]
    fn gemma4_shared_kv_layers_have_no_cache() {
        let p = profile(&[
            ("general.architecture", V::Str("gemma4")),
            ("gemma4.block_count", V::U32(42)),
            ("gemma4.attention.head_count", V::U32(8)),
            ("gemma4.attention.head_count_kv", V::U32(2)),
            ("gemma4.attention.key_length", V::U32(512)),
            ("gemma4.attention.value_length", V::U32(512)),
            ("gemma4.attention.sliding_window", V::U32(512)),
            ("gemma4.attention.shared_kv_layers", V::U32(18)),
            ("gemma4.attention.sliding_window_pattern", V::Bools(&gemma_pattern(42))),
            ("gemma4.attention.key_length_swa", V::U32(256)),
            ("gemma4.attention.value_length_swa", V::U32(256)),
        ]);
        assert_eq!((p.count(LayerKind::Full), p.count(LayerKind::Swa), p.count(LayerKind::NoKv)), (4, 20, 18));
        assert_eq!(p.full_bytes_per_token, 4 * 2 * 1024 * 2);
        assert_eq!(p.swa_bytes_per_cell, 20 * 2 * 512 * 2);
    }

    #[test]
    fn gemma3_without_a_pattern_key_uses_llama_cpp_default() {
        let p = profile(&[
            ("general.architecture", V::Str("gemma3")),
            ("gemma3.block_count", V::U32(26)),
            ("gemma3.attention.head_count", V::U32(4)),
            ("gemma3.attention.head_count_kv", V::U32(1)),
            ("gemma3.attention.key_length", V::U32(256)),
            ("gemma3.attention.value_length", V::U32(256)),
            ("gemma3.attention.sliding_window", V::U32(512)),
            ("tokenizer.ggml.tokens", V::Strs(&["a", "b"])),
        ]);
        assert_eq!((p.count(LayerKind::Full), p.count(LayerKind::Swa)), (4, 22));
        assert_eq!(p.full_bytes_per_token, 4 * 512 * 2);
        assert_eq!(p.swa_bytes_per_cell, 22 * 512 * 2);
        assert_eq!(p.n_vocab, 2);
    }

    fn qwen35(blocks: u32, kv_heads: u32, inner: u32, time_step_rank: u32) -> KvProfile {
        profile(&[
            ("general.architecture", V::Str("qwen35")),
            ("qwen35.block_count", V::U32(blocks)),
            ("qwen35.attention.head_count", V::U32(16)),
            ("qwen35.attention.head_count_kv", V::U32(kv_heads)),
            ("qwen35.attention.key_length", V::U32(256)),
            ("qwen35.attention.value_length", V::U32(256)),
            ("qwen35.ssm.conv_kernel", V::U32(4)),
            ("qwen35.ssm.state_size", V::U32(128)),
            ("qwen35.ssm.group_count", V::U32(16)),
            ("qwen35.ssm.time_step_rank", V::U32(time_step_rank)),
            ("qwen35.ssm.inner_size", V::U32(inner)),
            ("qwen35.full_attention_interval", V::U32(4)),
            ("qwen35.nextn_predict_layers", V::U32(1)),
        ])
    }

    #[test]
    fn qwen35_hybrid_charges_every_fourth_trunk_layer() {
        let p = qwen35(25, 2, 2048, 16);
        assert_eq!(
            (p.count(LayerKind::Full), p.count(LayerKind::Recurrent), p.count(LayerKind::NoKv)),
            (6, 18, 1)
        );
        assert_eq!(p.layers[3], LayerKind::Full);
        assert_eq!(p.layers[24], LayerKind::NoKv);
        assert_eq!(p.full_bytes_per_token, 6 * 2 * 512 * 2);
        // 18 layers × (conv 3·(2048 + 2·16·128) + state 128·2048) × f32.
        assert_eq!(p.recurrent_bytes_per_seq, 18 * (3 * 6144 + 128 * 2048) * 4);

        let p4b = qwen35(33, 4, 4096, 32);
        assert_eq!(p4b.full_bytes_per_token, 8 * 4 * 512 * 2);
        assert_eq!(p4b.recurrent_bytes_per_seq, 24 * (3 * 8192 + 128 * 4096) * 4);
    }

    #[test]
    fn plain_transformer_charges_every_layer() {
        let p = profile(&[
            ("general.architecture", V::Str("qwen3moe")),
            ("qwen3moe.block_count", V::U32(48)),
            ("qwen3moe.attention.head_count", V::U32(32)),
            ("qwen3moe.attention.head_count_kv", V::U32(4)),
            ("qwen3moe.attention.key_length", V::U32(128)),
            ("qwen3moe.attention.value_length", V::U32(128)),
        ]);
        assert_eq!(p.count(LayerKind::Full), 48);
        assert_eq!(p.full_bytes_per_token, 48 * 4 * 256 * 2);
        assert_eq!((p.swa_bytes_per_cell, p.n_swa, p.recurrent_bytes_per_seq), (0, 0, 0));
    }

    #[test]
    fn head_dim_defaults_to_embedding_over_heads() {
        let p = profile(&[
            ("general.architecture", V::Str("llama")),
            ("llama.block_count", V::U32(2)),
            ("llama.embedding_length", V::U32(4096)),
            ("llama.attention.head_count", V::U32(32)),
        ]);
        // No head_count_kv: one KV head per attention head, 128 wide.
        assert_eq!(p.full_bytes_per_token, 2 * 32 * 256 * 2);
    }

    #[test]
    fn unknown_sliding_window_arch_costs_as_full_attention() {
        let p = profile(&[
            ("general.architecture", V::Str("newarch")),
            ("newarch.block_count", V::U32(4)),
            ("newarch.attention.head_count", V::U32(8)),
            ("newarch.attention.head_count_kv", V::U32(2)),
            ("newarch.attention.key_length", V::U32(64)),
            ("newarch.attention.sliding_window", V::U32(256)),
        ]);
        assert_eq!(p.count(LayerKind::Full), 4);
        assert_eq!(p.n_swa, 0);
    }

    #[test]
    fn missing_block_count_is_no_profile() {
        let file = temp_gguf(&header(&[("general.architecture", V::Str("llama"))]));
        assert!(KvProfile::from_gguf(file.path().to_str().unwrap()).is_none());
    }

    /// GGUF chat models under `$SLP_KV_MODELS_DIR`, for checks against real
    /// headers (tests run with an isolated HOME, so it has no default).
    pub(crate) fn models_on_disk() -> Vec<std::path::PathBuf> {
        let Some(root) = std::env::var_os("SLP_KV_MODELS_DIR") else { return Vec::new() };
        let mut out = Vec::new();
        let mut stack = vec![std::path::PathBuf::from(root)];
        while let Some(dir) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&dir) else { continue };
            for entry in entries.flatten() {
                let path = entry.path();
                let name = path.file_name().unwrap_or_default().to_string_lossy();
                if path.is_dir() && !name.starts_with('.') && name != "embeddings" {
                    stack.push(path);
                } else if name.ends_with(".gguf") && !name.contains("mmproj") {
                    out.push(path);
                }
            }
        }
        out.sort();
        out
    }

    #[test]
    #[ignore = "reads the models under $SLP_KV_MODELS_DIR"]
    fn profiles_models_on_disk() {
        for path in models_on_disk() {
            let p = KvProfile::from_gguf(path.to_str().unwrap()).unwrap();
            println!(
                "{:<40} {:<9} full={:>2} swa={:>2} recr={:>2} nokv={:>2}  {:>6} B/tok  swa {:>6} B/cell × {:>4}  recr {:>9} B/seq  vocab {}",
                path.file_name().unwrap().to_string_lossy(),
                p.arch,
                p.count(LayerKind::Full),
                p.count(LayerKind::Swa),
                p.count(LayerKind::Recurrent),
                p.count(LayerKind::NoKv),
                p.full_bytes_per_token,
                p.swa_bytes_per_cell,
                p.n_swa,
                p.recurrent_bytes_per_seq,
                p.n_vocab,
            );
        }
    }
}
