//! A stream whose generation llama.cpp rejects says why, rather than ending
//! empty.
//!
//! An 8k-context model handed a 12k-token tool conversation failed with
//! "Requested tokens (12337) exceed context window of 8192"; the error was
//! only logged, the stream yielded nothing, and the chat router (which reads
//! an `Error generating response` reply as a failure) saw an empty answer and
//! ended the turn on a bare `stop`: the user got no reply and no reason.

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::json;

use smartloop::llms::base_llm::{BaseLLM, CallOptions};
use smartloop::llms::llama_cpp::{ChatCompletionOutput, ChatCompletionRequest, LlamaCpp, LlamaModel, LlamaState, LlamaToken};
use smartloop::llms::tool_calls::with_tools_and_messages;

/// A model that rejects every request, as llama.cpp does a prompt past its
/// window.
#[derive(Default)]
struct Rejecting {
    state: LlamaState,
}

impl LlamaModel for Rejecting {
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
        anyhow::bail!("Requested tokens (12337) exceed context window of 8192")
    }
}

fn llm() -> LlamaCpp {
    LlamaCpp::new(Arc::new(Rejecting::default()), "p", false, None)
}

fn streamed(llm: &LlamaCpp, prompt: &str) -> String {
    llm.stream(prompt, CallOptions::default()).map(|chunk| chunk.text).collect()
}

#[test]
fn test_a_rejected_generation_streams_its_error() {
    let text = streamed(&llm(), "where is paris");
    assert_eq!(text, "Error generating response: Requested tokens (12337) exceed context window of 8192");
}

#[test]
fn test_a_rejected_tool_conversation_streams_its_error() {
    let tools = vec![json!({"type": "function", "function": {"name": "explore", "parameters": {"type": "object"}}})];
    let messages = vec![json!({"role": "user", "content": "add the themes"})];
    let text = streamed(&llm(), &with_tools_and_messages(&tools, &messages));
    assert!(text.starts_with("Error generating response: Requested tokens"), "{text}");
}
