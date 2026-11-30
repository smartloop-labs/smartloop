//! How a model's llama.cpp memory (KV cache, sliding-window cache,
//! recurrent state) grows with context, read from its GGUF header.
//!
//! The layer rules mirror llama.cpp's hparams loading and
//! `llama_model::create_memory` for the vendored llama-cpp-sys-2.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::SystemTime;

use once_cell::sync::Lazy;
use parking_lot::Mutex;

use crate::llms::gguf_header::GgufHeader;

const LOG_TARGET: &str = "smartloop.llms.kv_profile";

/// A file's size and modification time, to tell when it changed.
type FileStamp = (u64, Option<SystemTime>);

/// Bytes per K/V element; the cache type is never overridden, so f16.
const KV_ELEM_BYTES: u64 = 2;

/// Bytes per recurrent-state element; llama.cpp keeps it in f32.
const RECURRENT_ELEM_BYTES: u64 = 4;

/// Bytes per f32 element of a compute-buffer tile.
const COMPUTE_ELEM_BYTES: u64 = 4;

/// llama.cpp pads each sliding-window cache stream to this many cells.
const SWA_CELL_PAD: u64 = 256;

/// Context sizes are rounded down to this, as llama.cpp's own fitter does.
const CTX_ALIGN: u64 = 256;

/// llama.cpp takes n_ctx as a u32.
const MAX_CTX: u64 = u32::MAX as u64;

/// llama.cpp's default for `swa_full`, which every context here keeps: the
/// sliding-window layers get a cell per context token, like full ones.
pub const LLAMA_DEFAULT_SWA_FULL: bool = true;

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

/// The K and V bytes one cache cell costs, summed over a group of layers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LayerGroup {
    pub layers: u64,
    pub k_bytes: u64,
    pub v_bytes: u64,
}

impl LayerGroup {
    /// Bytes per cell. Without flash attention V is stored transposed and
    /// llama.cpp pads every layer's V row to the widest, `v_row_max`.
    pub fn bytes_per_cell(&self, flash_attn: bool, v_row_max: u64) -> u64 {
        let v = if flash_attn { self.v_bytes } else { self.v_bytes.max(v_row_max * self.layers) };
        self.k_bytes + v
    }
}

/// Per-model memory costs that scale with context and sequences.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct KvProfile {
    pub arch: String,
    pub layers: Vec<LayerKind>,
    /// Full-attention layers, per context token.
    pub full: LayerGroup,
    /// Sliding-window layers, per cache cell.
    pub swa: LayerGroup,
    /// Widest V row of any layer, in bytes.
    pub v_row_max: u64,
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

/// The llama.cpp context parameters that change how much memory a context
/// of a given size takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextShape {
    /// Parallel sequences (`n_seq_max`); each gets its own cache stream.
    pub n_seq: u32,
    pub n_ubatch: u32,
    pub flash_attn: bool,
    /// Sliding-window layers cache the whole context instead of the window.
    pub swa_full: bool,
    /// Context checkpoints kept per sequence.
    pub checkpoints: u32,
}

impl ContextShape {
    /// One sequence, llama.cpp's default `swa_full`, no checkpoints.
    pub fn single(n_ubatch: u32, flash_attn: bool) -> Self {
        Self { n_seq: 1, n_ubatch, flash_attn, swa_full: LLAMA_DEFAULT_SWA_FULL, checkpoints: 0 }
    }
}

/// Estimated memory of a context beyond the model weights, by part.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KvEstimate {
    pub full: u64,
    pub swa: u64,
    pub recurrent: u64,
    pub compute: u64,
    pub checkpoints: u64,
}

impl KvEstimate {
    pub fn total(&self) -> u64 {
        self.full + self.swa + self.recurrent + self.compute + self.checkpoints
    }
}

impl std::fmt::Display for KvEstimate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
        write!(
            f,
            "{:.0} MiB (full {:.0}, swa {:.0}, recurrent {:.0}, compute {:.0}, checkpoints {:.0})",
            mib(self.total()),
            mib(self.full),
            mib(self.swa),
            mib(self.recurrent),
            mib(self.compute),
            mib(self.checkpoints)
        )
    }
}

impl KvProfile {
    /// Profile the GGUF at `path`; `None` if the header is unreadable or
    /// lacks the layer count.
    pub fn from_gguf(path: &str) -> Option<Self> {
        Self::from_header(&GgufHeader::read(path)?)
    }

    /// [`Self::from_gguf`], remembered per path until the file's size or
    /// modification time changes.
    pub fn cached(path: &str) -> Option<Arc<Self>> {
        static CACHE: Lazy<Mutex<HashMap<String, (FileStamp, Option<Arc<KvProfile>>)>>> = Lazy::new(Default::default);
        let meta = std::fs::metadata(path).ok()?;
        let stamp = (meta.len(), meta.modified().ok());
        if let Some((seen, profile)) = CACHE.lock().get(path) {
            if *seen == stamp {
                return profile.clone();
            }
        }
        let profile = Self::from_gguf(path).map(Arc::new);
        CACHE.lock().insert(path.to_string(), (stamp, profile.clone()));
        profile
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
        let mut full = LayerGroup::default();
        let mut swa = LayerGroup::default();
        let mut recurrent_bytes_per_seq = 0;
        let mut v_row_max = 0;
        for (il, kind) in layers.iter().enumerate() {
            let kv_heads = u64::from(n_head_kv[il]);
            let (k_len, v_len) = if is_swa[il] { (key_len_swa, value_len_swa) } else { (key_len, value_len) };
            let (k_row, v_row) = (kv_heads * u64::from(k_len) * KV_ELEM_BYTES, kv_heads * u64::from(v_len) * KV_ELEM_BYTES);
            // llama.cpp takes the widest V over every layer, cached or not.
            v_row_max = v_row_max.max(v_row);
            let group = match kind {
                LayerKind::Full => &mut full,
                LayerKind::Swa => &mut swa,
                LayerKind::Recurrent => {
                    recurrent_bytes_per_seq += recurrent_per_layer * RECURRENT_ELEM_BYTES;
                    continue;
                }
                LayerKind::NoKv => continue,
            };
            group.layers += 1;
            group.k_bytes += k_row;
            group.v_bytes += v_row;
        }

        let n_vocab = h
            .array_len("tokenizer.ggml.tokens")
            .or_else(|| h.arch_int("vocab_size").map(|v| v.max(0) as u64))
            .unwrap_or(0);
        Some(Self {
            arch,
            layers,
            full,
            swa,
            v_row_max,
            n_swa: if swa.layers > 0 { n_swa } else { 0 },
            recurrent_bytes_per_seq,
            n_head_max: n_head_scalar,
            n_vocab,
            context_length: h.arch_int("context_length").and_then(|v| u32::try_from(v).ok()),
        })
    }

    pub fn count(&self, kind: LayerKind) -> usize {
        self.layers.iter().filter(|k| **k == kind).count()
    }

    /// KV bytes per context token across the full-attention layers.
    pub fn full_bytes_per_token(&self, flash_attn: bool) -> u64 {
        self.full.bytes_per_cell(flash_attn, self.v_row_max)
    }

    /// KV bytes per cache cell across the sliding-window layers.
    pub fn swa_bytes_per_cell(&self, flash_attn: bool) -> u64 {
        self.swa.bytes_per_cell(flash_attn, self.v_row_max)
    }

    /// Sliding-window cells one sequence's cache stream holds.
    fn swa_cells_per_seq(&self, n_ctx_seq: u64, shape: ContextShape) -> u64 {
        if self.swa.layers == 0 {
            0
        } else if shape.swa_full {
            n_ctx_seq
        } else {
            let cells = n_ctx_seq.min(u64::from(self.n_swa) + u64::from(shape.n_ubatch.max(1)));
            cells.div_ceil(SWA_CELL_PAD) * SWA_CELL_PAD
        }
    }

    /// Memory a context of `n_ctx` tokens (across all sequences) takes on
    /// top of the weights.
    ///
    /// The compute buffer is the larger of the logits tile and, without
    /// flash attention, the n_head × n_ubatch × n_kv f32 KQ tile: llama.cpp
    /// reuses one buffer for both. Graph scratch around them (100–400 MiB)
    /// is left to the callers' load overhead.
    pub fn estimate(&self, n_ctx: u64, shape: ContextShape) -> KvEstimate {
        let n_seq = u64::from(shape.n_seq.max(1));
        let n_ubatch = u64::from(shape.n_ubatch.max(1));
        let n_ctx_seq = n_ctx / n_seq;
        let swa_cells = self.swa_cells_per_seq(n_ctx_seq, shape);

        let logits = n_ubatch * self.n_vocab * COMPUTE_ELEM_BYTES;
        let kq = if shape.flash_attn {
            0
        } else {
            let n_kv = if self.full.layers > 0 { n_ctx_seq } else { swa_cells };
            u64::from(self.n_head_max) * n_ubatch * n_kv * COMPUTE_ELEM_BYTES
        };
        KvEstimate {
            full: self.full_bytes_per_token(shape.flash_attn).saturating_mul(n_ctx),
            swa: self.swa_bytes_per_cell(shape.flash_attn).saturating_mul(swa_cells * n_seq),
            recurrent: self.recurrent_bytes_per_seq * n_seq,
            compute: logits.max(kq),
            checkpoints: self.checkpoint_bytes(n_ctx_seq, shape.flash_attn) * u64::from(shape.checkpoints) * n_seq,
        }
    }

    /// One sequence's state snapshot: its recurrent state and the
    /// sliding-window cells it can see.
    pub fn checkpoint_bytes(&self, n_ctx_seq: u64, flash_attn: bool) -> u64 {
        self.recurrent_bytes_per_seq + self.swa_bytes_per_cell(flash_attn) * n_ctx_seq.min(u64::from(self.n_swa))
    }

    /// The widest context (across all sequences) whose estimate fits in
    /// `budget_bytes`, rounded down to 256. It is capped at `ceiling` and
    /// the trained context length, and never under `floor`.
    pub fn ctx_for_budget(&self, budget_bytes: u64, shape: ContextShape, floor: u64, ceiling: u64) -> u64 {
        let n_seq = u64::from(shape.n_seq.max(1));
        let trained = self.context_length.map_or(u64::MAX, |n| u64::from(n).saturating_mul(n_seq));
        let cap = ceiling.min(trained).min(MAX_CTX);
        let fits = |n_ctx: u64| self.estimate(n_ctx, shape).total() <= budget_bytes;

        // The estimate only grows with n_ctx: find the last size that fits.
        let widest = if fits(cap) {
            cap
        } else {
            let (mut lo, mut hi) = (0, cap);
            while lo + 1 < hi {
                let mid = lo + (hi - lo) / 2;
                if fits(mid) { lo = mid } else { hi = mid }
            }
            lo
        };
        (widest / CTX_ALIGN * CTX_ALIGN).max(floor)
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

    fn gemma4_12b() -> KvProfile {
        let pattern = gemma_pattern(48);
        let kv_heads: Vec<u32> = pattern.iter().map(|swa| if *swa { 8 } else { 1 }).collect();
        profile(&[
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
            ("gemma4.vocab_size", V::U32(262144)),
        ])
    }

    #[test]
    fn gemma4_12b_costs_only_global_layers_per_token() {
        let p = gemma4_12b();
        assert_eq!((p.count(LayerKind::Full), p.count(LayerKind::Swa)), (8, 40));
        assert_eq!(p.full_bytes_per_token(true), 8 * 1 * 1024 * 2);
        assert_eq!(p.swa_bytes_per_cell(true), 40 * 8 * 512 * 2);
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
        assert_eq!(p.full_bytes_per_token(true), 4 * 2 * 1024 * 2);
        assert_eq!(p.swa_bytes_per_cell(true), 20 * 2 * 512 * 2);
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
        assert_eq!(p.full_bytes_per_token(true), 4 * 512 * 2);
        assert_eq!(p.swa_bytes_per_cell(true), 22 * 512 * 2);
        assert_eq!(p.n_vocab, 2);
    }

    fn qwen35(blocks: u32, kv_heads: u32, inner: u32, time_step_rank: u32) -> KvProfile {
        profile(&[
            ("general.architecture", V::Str("qwen35")),
            ("qwen35.block_count", V::U32(blocks)),
            ("qwen35.context_length", V::U32(262144)),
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
        assert_eq!(p.full_bytes_per_token(true), 6 * 2 * 512 * 2);
        // 18 layers × (conv 3·(2048 + 2·16·128) + state 128·2048) × f32.
        assert_eq!(p.recurrent_bytes_per_seq, 18 * (3 * 6144 + 128 * 2048) * 4);

        let p4b = qwen35(33, 4, 4096, 32);
        assert_eq!(p4b.full_bytes_per_token(true), 8 * 4 * 512 * 2);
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
        assert_eq!(p.full_bytes_per_token(true), 48 * 4 * 256 * 2);
        assert_eq!((p.swa_bytes_per_cell(true), p.n_swa, p.recurrent_bytes_per_seq), (0, 0, 0));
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
        assert_eq!(p.full_bytes_per_token(true), 2 * 32 * 256 * 2);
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

    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;

    /// A context that sizes sliding-window layers to the window.
    fn windowed(flash_attn: bool) -> ContextShape {
        ContextShape { swa_full: false, ..ContextShape::single(512, flash_attn) }
    }

    #[test]
    fn sliding_window_cache_is_window_plus_ubatch_padded() {
        let p = gemma4_12b();
        let e = p.estimate(65536, windowed(true));
        // llama.cpp allocates PAD(1024 + 512, 256) = 1536 cells.
        assert_eq!(e.swa, 1536 * p.swa_bytes_per_cell(true));
        assert_eq!(e.full, 65536 * 16384);
        // A context shorter than the window caps the cache at the context.
        assert_eq!(p.estimate(700, windowed(true)).swa, 768 * p.swa_bytes_per_cell(true));
    }

    #[test]
    fn a_full_sliding_window_cache_grows_with_the_context() {
        // llama.cpp's default `swa_full`: 32768 cells × 40 layers = 10GiB.
        let p = gemma4_12b();
        assert_eq!(p.estimate(32768, ContextShape::single(512, true)).swa, 10 * GIB);
    }

    #[test]
    fn without_flash_attention_v_rows_pad_to_the_widest_layer() {
        // Gemma 4 12B's global V rows (1 head × 512) pad to the sliding
        // layers' 8 × 256: llama.cpp reports V 1024MiB vs K 256MiB at 32k.
        let p = gemma4_12b();
        let e = p.estimate(32768, ContextShape::single(512, false));
        assert_eq!(e.full, 256 * MIB + 1024 * MIB);
        assert_eq!(p.estimate(32768, ContextShape::single(512, true)).full, 512 * MIB);
    }

    #[test]
    fn compute_buffer_is_the_larger_of_logits_and_kq() {
        let p = gemma4_12b();
        // llama.cpp at 32k reports 527MiB with flash attention and 1216MiB
        // without; the difference is graph scratch.
        assert_eq!(p.estimate(32768, ContextShape::single(512, true)).compute, 512 * MIB);
        assert_eq!(p.estimate(32768, ContextShape::single(512, false)).compute, 1024 * MIB);
        // A short context's KQ tile is smaller than the logits.
        assert_eq!(p.estimate(4096, ContextShape::single(512, false)).compute, 512 * MIB);
    }

    #[test]
    fn checkpoints_copy_recurrent_state_and_the_window() {
        let gemma = gemma4_12b();
        // Measured ~320MB per Gemma sliding-window checkpoint.
        assert_eq!(gemma.checkpoint_bytes(65536, true), 1024 * gemma.swa_bytes_per_cell(true));
        let qwen = qwen35(33, 4, 4096, 32);
        assert_eq!(qwen.checkpoint_bytes(65536, true), qwen.recurrent_bytes_per_seq);
        let shape = ContextShape { checkpoints: 3, ..ContextShape::single(512, true) };
        assert_eq!(qwen.estimate(8192, shape).checkpoints, 3 * qwen.recurrent_bytes_per_seq);
    }

    #[test]
    fn each_sequence_gets_its_own_window_and_state() {
        let gemma = gemma4_12b();
        let shape = ContextShape { n_seq: 4, ..windowed(true) };
        assert_eq!(gemma.estimate(4 * 8192, shape).swa, 4 * 1536 * gemma.swa_bytes_per_cell(true));
        let qwen = qwen35(25, 2, 2048, 16);
        assert_eq!(qwen.estimate(4 * 8192, shape).recurrent, 4 * qwen.recurrent_bytes_per_seq);
    }

    #[test]
    fn budget_inverts_the_estimate() {
        for p in [gemma4_12b(), qwen35(33, 4, 4096, 32)] {
            for shape in [windowed(true), windowed(false), ContextShape::single(512, false)] {
                for n_ctx in [16384u64, 40960, 100_352] {
                    let budget = p.estimate(n_ctx, shape).total();
                    let got = p.ctx_for_budget(budget, shape, 0, u64::MAX);
                    assert_eq!(got, n_ctx, "{} {shape:?}", p.arch);
                }
            }
        }
    }

    #[test]
    fn budget_respects_floor_ceiling_and_trained_length() {
        let p = gemma4_12b();
        let shape = windowed(true);
        assert_eq!(p.ctx_for_budget(0, shape, 4096, u64::MAX), 4096);
        assert_eq!(p.ctx_for_budget(100 * GIB, shape, 4096, 131072), 131072);
        assert_eq!(p.ctx_for_budget(100 * GIB, shape, 4096, u64::MAX), 262144);
        let no_kv = KvProfile { n_vocab: 0, context_length: None, ..KvProfile::default() };
        assert_eq!(no_kv.ctx_for_budget(GIB, shape, 0, 65536), 65536);
    }

    #[test]
    fn hybrid_gets_a_wider_window_than_a_dense_model_of_equal_layers() {
        // 12GB spare: the 4B hybrid charges 32KiB/token, a dense 33-layer
        // model with the same heads would charge 4x that.
        let hybrid = qwen35(33, 4, 4096, 32);
        let all_full = LayerGroup { layers: 32, k_bytes: 32 * 4 * 256 * 2, v_bytes: 32 * 4 * 256 * 2 };
        let dense = KvProfile { full: all_full, recurrent_bytes_per_seq: 0, ..hybrid.clone() };
        let shape = ContextShape::single(512, true);
        let wide = hybrid.ctx_for_budget(12 * GIB, shape, 0, u64::MAX);
        let narrow = dense.ctx_for_budget(12 * GIB, shape, 0, u64::MAX);
        assert_eq!(wide, 262144);
        assert!(narrow < 100_000, "{narrow}");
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
                p.full_bytes_per_token(true),
                p.swa_bytes_per_cell(true),
                p.n_swa,
                p.recurrent_bytes_per_seq,
                p.n_vocab,
            );
        }
    }

    /// Prints each model's estimate next to llama.cpp's own memory
    /// breakdown for the same context, simulated with `no_alloc` so nothing
    /// is allocated. `SLP_KV_N_CTX` sets the context (default 32768).
    #[test]
    #[ignore = "simulates llama.cpp allocations for the models under $SLP_KV_MODELS_DIR"]
    fn compare_with_llama_cpp_allocation() {
        use std::num::NonZeroU32;

        use llama_cpp_2::context::params::LlamaContextParams;
        use llama_cpp_2::llama_backend::LlamaBackend;
        use llama_cpp_2::model::LlamaModel;
        use llama_cpp_2::model::params::LlamaModelParams;

        let backend = LlamaBackend::init().unwrap();
        let n_ctx: u32 = std::env::var("SLP_KV_N_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(32768);
        for path in models_on_disk() {
            let path = path.to_str().unwrap();
            let profile = KvProfile::from_gguf(path).unwrap();
            let params = LlamaModelParams::default().with_n_gpu_layers(u32::MAX).with_no_alloc(true);
            let model = LlamaModel::load_from_file(&backend, path, &params).unwrap();
            for flash_attn in [false, true] {
                let cparams = LlamaContextParams::default()
                    .with_n_ctx(NonZeroU32::new(n_ctx))
                    .with_n_batch(1024)
                    .with_n_ubatch(512)
                    .with_flash_attention_policy(i32::from(flash_attn));
                let ctx = model.new_context(&backend, cparams).unwrap();
                eprintln!(
                    "=== {} n_ctx={n_ctx} flash_attn={flash_attn}: estimated {}",
                    path.rsplit('/').next().unwrap_or(path),
                    profile.estimate(u64::from(n_ctx), ContextShape::single(512, flash_attn))
                );
                ctx.print_memory_breakdown();
            }
        }
    }
}
