//! A local model's context is sized from the memory it has, on a discrete
//! GPU as on Apple Silicon, at the KV cost its own layers incur.
//!
//! On CUDA and Vulkan the context was a fixed 8192, VRAM unread: a 27B model
//! on a 40GB A100 couldn't hold its tools, one source file and an answer,
//! and every request that read a file failed with "Requested tokens (12337)
//! exceed context window of 8192".

use smartloop::api::services::model_service::widened_ctx_cap;
use smartloop::llms::kv_profile::{ContextShape, KvProfile, LayerGroup};
use smartloop::llms::llm_factory::LlmFactory;

const SHAPE: ContextShape = ContextShape { n_seq: 1, n_ubatch: 512, flash_attn: false, swa_full: true, checkpoints: 0 };

/// `layers` full-attention layers of 4 KV heads × `head_dim`.
fn profile(layers: u64, head_dim: u64, recurrent_bytes_per_seq: u64) -> KvProfile {
    let row = 4 * head_dim * 2;
    KvProfile {
        full: LayerGroup { layers, k_bytes: layers * row, v_bytes: layers * row },
        v_row_max: row,
        recurrent_bytes_per_seq,
        n_head_max: 24,
        n_vocab: 152_064,
        context_length: Some(262_144),
        ..KvProfile::default()
    }
}

/// Qwen3-Coder-30B-A3B: 48 full-attention layers × 4 KV heads × 128.
fn dense() -> KvProfile {
    profile(48, 128, 0)
}

/// Qwen3.8-27B: only 16 of its 64 layers keep a KV cache.
fn hybrid() -> KvProfile {
    profile(16, 256, 157_000_000)
}

#[test]
fn test_a_27b_model_on_a_40gb_gpu_gets_a_wide_context() {
    // ~16GB of weights, ~38GB of the A100's 40GB free.
    let n_ctx = LlmFactory::ctx_for_memory(38.0, 40.0, 16.0, Some(&hybrid()), SHAPE, 8192);
    assert!(n_ctx >= 120_000, "{n_ctx}");
}

#[test]
fn test_a_hybrid_model_outgrows_a_dense_one_in_the_same_memory() {
    // A 4B hybrid sat at the 16k floor on a 24GB machine with memory free.
    let hybrid = LlmFactory::ctx_for_memory(10.0, 24.0, 3.0, Some(&hybrid()), SHAPE, 4096);
    let dense = LlmFactory::ctx_for_memory(10.0, 24.0, 3.0, Some(&dense()), SHAPE, 4096);
    assert!(hybrid > dense, "{hybrid} vs {dense}");
    assert!(dense > 16384, "{dense}");
}

#[test]
fn test_flash_attention_widens_the_window() {
    let with_fa = ContextShape { flash_attn: true, ..SHAPE };
    let narrow = LlmFactory::ctx_for_memory(14.0, 64.0, 3.0, Some(&hybrid()), SHAPE, 4096);
    let wide = LlmFactory::ctx_for_memory(14.0, 64.0, 3.0, Some(&hybrid()), with_fa, 4096);
    assert!(wide > narrow, "{wide} vs {narrow}");
}

#[test]
fn test_the_context_stops_at_the_devices_ceiling() {
    // An 80GB GPU with room for far more still stops at 128k.
    assert_eq!(LlmFactory::ctx_for_memory(78.0, 80.0, 4.0, Some(&dense()), SHAPE, 8192), 131072);
    // A 24GB one at its own ceiling.
    assert_eq!(LlmFactory::ctx_for_memory(23.0, 24.0, 2.0, Some(&hybrid()), SHAPE, 8192), 65536);
}

#[test]
fn test_a_tight_gpu_keeps_the_floor() {
    // Weights fill it: no room for a cache, the default context stays.
    assert_eq!(LlmFactory::ctx_for_memory(17.0, 24.0, 16.0, Some(&dense()), SHAPE, 8192), 8192);
    // A little room still doesn't take it below the floor.
    assert_eq!(LlmFactory::ctx_for_memory(19.0, 24.0, 16.0, Some(&dense()), SHAPE, 8192), 8192);
    // Apple Silicon's floor is its own.
    assert_eq!(LlmFactory::ctx_for_memory(5.0, 8.0, 4.0, Some(&dense()), SHAPE, 4096), 4096);
}

#[test]
fn test_a_model_without_a_profile_keeps_the_floor() {
    assert_eq!(LlmFactory::ctx_for_memory(78.0, 80.0, 4.0, None, SHAPE, 8192), 8192);
}

#[test]
fn test_a_large_models_cap_widens_with_free_vram() {
    // Reported VRAM now reaches the large-model cap: 16384 is its floor, not
    // its size, on a 40GB GPU with a 16GB model.
    let cap = widened_ctx_cap(16384, Some(262144), 38.0, 40.0, 16.0, 1.0, &dense(), SHAPE);
    assert!(cap > 16384, "{cap}");
    assert!(cap <= 131072, "{cap}");
}
