//! A plain chat turn reports what its model call used in the `chat.usage`
//! frame: the stream's own usage when the model reports one, a count of the
//! prompt and reply when it doesn't.

use serde_json::Value;
use serial_test::serial;

use smartloop::llms::base_llm::{GenerationChunk, LlmUsage};

use crate::shared::api_chat::chunk;
use crate::test_stream_opening_buffer::{request, run, service_with};

/// The turn's one `chat.usage` frame.
fn usage_frame(events: &[String]) -> Value {
    let frames: Vec<Value> = events
        .iter()
        .filter_map(|e| e.strip_prefix("data: "))
        .filter_map(|e| serde_json::from_str::<Value>(e.trim()).ok())
        .filter(|e| e["object"] == "chat.usage")
        .collect();
    assert_eq!(frames.len(), 1, "{events:?}");
    frames[0].clone()
}

#[tokio::test]
#[serial]
async fn test_the_frame_carries_the_models_reported_usage() {
    let usage = LlmUsage {
        model: "gemma-4b".into(),
        prompt_tokens: 812,
        completion_tokens: 9,
        cache_read_tokens: 790,
        cache_creation_tokens: 0,
    };
    let reported = usage.clone();
    let svc = service_with(
        move |_, _| {
            let last = GenerationChunk { text: String::new(), usage: Some(reported.clone()) };
            Box::new(vec![Ok(chunk("Jordan Rivera.")), Ok(last)].into_iter())
        },
        "",
        None,
    );

    let frame = usage_frame(&run(request(), &svc).await);

    assert_eq!(frame["model"], "gemma-4b");
    assert_eq!(frame["prompt_tokens"], 812);
    assert_eq!(frame["completion_tokens"], 9);
    assert_eq!(frame["total_tokens"], 821);
    assert_eq!(frame["cache_read_tokens"], 790);
    assert_eq!(frame["max_context_tokens"], 4096);
}

#[tokio::test]
#[serial]
async fn test_a_model_that_reports_nothing_is_counted() {
    let svc = service_with(|_, _| Box::new(vec![Ok(chunk("Jordan Rivera."))].into_iter()), "", None);

    let frame = usage_frame(&run(request(), &svc).await);

    assert_eq!(frame["prompt_tokens"], 10);
    assert_eq!(frame["completion_tokens"], 10);
    assert_eq!(frame["cache_read_tokens"], 0);
}
