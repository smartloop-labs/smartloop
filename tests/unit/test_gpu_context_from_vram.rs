//! A local model's context is sized from the memory it has, on a discrete
//! GPU as on Apple Silicon.
//!
//! On CUDA and Vulkan the context was a fixed 8192, VRAM unread: a 27B model
//! on a 40GB A100 couldn't hold its tools, one source file and an answer,
//! and every request that read a file failed with "Requested tokens (12337)
//! exceed context window of 8192".

use smartloop::api::services::model_service::widened_ctx_cap;
use smartloop::llms::llm_factory::LlmFactory;

#[test]
fn test_a_27b_model_on_a_40gb_gpu_gets_a_wide_context() {
    // ~16GB of weights, ~38GB of the A100's 40GB free.
    let n_ctx = LlmFactory::ctx_for_memory(38.0, 40.0, 16.0, 8192);
    assert_eq!(n_ctx, 81920, "20GB for the KV cache at 2GB per 8k");
}

#[test]
fn test_the_context_stops_at_the_devices_ceiling() {
    // An 80GB GPU with room for far more still stops at 128k.
    assert_eq!(LlmFactory::ctx_for_memory(78.0, 80.0, 4.0, 8192), 131072);
    // A 24GB one at its own ceiling.
    assert_eq!(LlmFactory::ctx_for_memory(23.0, 24.0, 2.0, 8192), 65536);
}

#[test]
fn test_a_tight_gpu_keeps_the_floor() {
    // Weights fill it: no room for a cache, the default context stays.
    assert_eq!(LlmFactory::ctx_for_memory(17.0, 24.0, 16.0, 8192), 8192);
    // A little room still doesn't take it below the floor.
    assert_eq!(LlmFactory::ctx_for_memory(19.0, 24.0, 16.0, 8192), 8192);
    // Apple Silicon's floor is its own.
    assert_eq!(LlmFactory::ctx_for_memory(5.0, 8.0, 4.0, 4096), 4096);
}

#[test]
fn test_a_large_models_cap_widens_with_free_vram() {
    // Reported VRAM now reaches the large-model cap: 16384 is its floor, not
    // its size, on a 40GB GPU with a 16GB model.
    let cap = widened_ctx_cap(16384, Some(262144), 38.0, 40.0, 16.0, 1.0);
    assert!(cap > 16384, "{cap}");
    assert!(cap <= 131072, "{cap}");
}
