//! `LlmUsage`: what a model call used, read the same way from every model
//! behind `BaseLLM`.

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::{Value, json};

use smartloop::llms::base_llm::{BaseLLM, CallOptions, GenerationChunk, LlmUsage};
use smartloop::llms::llama_cpp::{ChatCompletionOutput, ChatCompletionRequest, LlamaCpp, LlamaModel, LlamaState, LlamaToken};

#[test]
fn test_reads_openai_usage_with_cached_prompt_tokens() {
    let usage = LlmUsage::from_openai(
        "kimi-k2",
        &json!({
            "prompt_tokens": 1200,
            "completion_tokens": 80,
            "total_tokens": 1280,
            "prompt_tokens_details": {"cached_tokens": 1000, "cache_write_tokens": 150},
            "cost": 0.0042,
        }),
    );
    assert_eq!(
        usage,
        LlmUsage {
            model: "kimi-k2".into(),
            prompt_tokens: 1200,
            completion_tokens: 80,
            cache_read_tokens: 1000,
            cache_creation_tokens: 150,
        }
    );
}

#[test]
fn test_reads_input_output_style_usage() {
    let usage = LlmUsage::from_openai(
        "m",
        &json!({"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 4, "cache_creation_input_tokens": 3}),
    );
    assert_eq!((usage.prompt_tokens, usage.completion_tokens), (10, 5));
    assert_eq!((usage.cache_read_tokens, usage.cache_creation_tokens), (4, 3));
}

#[test]
fn test_missing_counts_are_zero() {
    assert_eq!(LlmUsage::from_openai("m", &json!({})), LlmUsage { model: "m".into(), ..Default::default() });
}

#[test]
fn test_add_sums_counts_and_keeps_the_latest_model() {
    let mut total = LlmUsage { model: "a".into(), prompt_tokens: 1, completion_tokens: 2, cache_read_tokens: 3, cache_creation_tokens: 4 };
    total.add(&LlmUsage { model: "b".into(), prompt_tokens: 10, completion_tokens: 20, cache_read_tokens: 30, cache_creation_tokens: 40 });
    assert_eq!(total, LlmUsage { model: "b".into(), prompt_tokens: 11, completion_tokens: 22, cache_read_tokens: 33, cache_creation_tokens: 44 });
}

/// A model that streams fixed chat chunks, the last with llama.cpp's usage.
#[derive(Default)]
struct Streaming {
    state: LlamaState,
    chunks: Vec<Value>,
}

impl LlamaModel for Streaming {
    fn state(&self) -> &LlamaState {
        &self.state
    }

    fn n_ctx(&self) -> usize {
        8192
    }

    fn metadata(&self) -> HashMap<String, String> {
        HashMap::from([("test.context_length".to_string(), "8192".to_string())])
    }

    fn tokenize(&self, text: &[u8]) -> anyhow::Result<Vec<LlamaToken>> {
        Ok(vec![1; text.len() / 4 + 1])
    }

    fn detokenize(&self, tokens: &[LlamaToken]) -> anyhow::Result<Vec<u8>> {
        Ok(vec![b'x'; tokens.len()])
    }

    fn create_chat_completion(&self, _request: ChatCompletionRequest) -> anyhow::Result<ChatCompletionOutput<'_>> {
        Ok(ChatCompletionOutput::Stream(Box::new(self.chunks.clone().into_iter())))
    }
}

fn delta(text: &str) -> Value {
    json!({"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": null}]})
}

#[test]
fn test_a_local_stream_ends_with_its_usage() {
    let model = Streaming {
        chunks: vec![
            delta("Hel"),
            delta("lo"),
            json!({
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 32}},
            }),
        ],
        ..Default::default()
    };
    let llm = LlamaCpp::new(Arc::new(model), "p", false, None);

    let chunks: Vec<GenerationChunk> = llm.stream("hi", CallOptions::default()).collect();

    assert_eq!(chunks.iter().map(|c| c.text.as_str()).collect::<String>(), "Hello");
    assert!(chunks[..chunks.len() - 1].iter().all(|c| c.usage.is_none()));
    let usage = chunks.last().unwrap().usage.clone().expect("the last chunk carries the usage");
    assert_eq!((usage.prompt_tokens, usage.completion_tokens, usage.cache_read_tokens), (40, 2, 32));
}

#[test]
fn test_a_local_stream_without_usage_reports_none() {
    let model = Streaming { chunks: vec![delta("Hi")], ..Default::default() };
    let llm = LlamaCpp::new(Arc::new(model), "p", false, None);

    let chunks: Vec<GenerationChunk> = llm.stream("hi", CallOptions::default()).collect();

    assert!(chunks.iter().all(|c| c.usage.is_none()));
}
