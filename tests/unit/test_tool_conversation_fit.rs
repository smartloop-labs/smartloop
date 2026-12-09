//! A tool conversation too long for the model's window is shortened to fit
//! rather than rejected.
//!
//! A 35B model loaded with a 21,248-token window (all the free memory held)
//! ran the MCP tool loop until its conversation, the catalog plus several
//! rounds of tool results, reached 28,607 tokens; llama.cpp rejected it with
//! "Requested tokens (28607) exceed context window of 21248".  A plain prompt
//! is cut to fit, but a tool conversation was sent as it was, since cutting
//! its text would break its JSON.  Its message contents are shortened
//! instead, oldest tool results first.

use std::collections::HashMap;
use std::sync::Arc;

use parking_lot::Mutex;
use serde_json::{json, Value};

use smartloop::agents::mcp::tool_loop::{turn_max_tokens, TURN_MAX_TOKENS};
use smartloop::llms::base_llm::{BaseLLM, CallOptions};
use smartloop::llms::llama_cpp::{ChatCompletionOutput, ChatCompletionRequest, LlamaCpp, LlamaModel, LlamaState, LlamaToken};
use smartloop::llms::tool_calls::with_tools_and_messages;

const N_CTX: usize = 21248;

/// A model with one token per byte that, like llama.cpp, rejects a request
/// whose prompt plus `max_tokens` doesn't fit its window, and records what
/// it was sent.
#[derive(Default)]
struct Windowed {
    state: LlamaState,
    sent: Mutex<Option<(Vec<Value>, usize)>>,
}

impl LlamaModel for Windowed {
    fn state(&self) -> &LlamaState {
        &self.state
    }

    fn n_ctx(&self) -> usize {
        N_CTX
    }

    fn metadata(&self) -> HashMap<String, String> {
        HashMap::from([
            ("test.context_length".to_string(), N_CTX.to_string()),
            ("tokenizer.chat_template".to_string(), "{% for tool in tools %}{{ tool }}{% endfor %}".to_string()),
        ])
    }

    fn tokenize(&self, text: &[u8]) -> anyhow::Result<Vec<LlamaToken>> {
        Ok(text.iter().map(|b| *b as LlamaToken).collect())
    }

    fn detokenize(&self, tokens: &[LlamaToken]) -> anyhow::Result<Vec<u8>> {
        Ok(tokens.iter().map(|t| *t as u8).collect())
    }

    fn create_chat_completion(&self, request: ChatCompletionRequest) -> anyhow::Result<ChatCompletionOutput<'_>> {
        let tools = request.tools.as_ref().map_or(0, |t| Value::Array(t.clone()).to_string().len());
        let prompt = tools + Value::Array(request.messages.clone()).to_string().len();
        let max_tokens = request.max_tokens.unwrap_or(0);
        *self.sent.lock() = Some((request.messages.clone(), max_tokens));
        if prompt >= N_CTX {
            anyhow::bail!("Requested tokens ({prompt}) exceed context window of {N_CTX}");
        }
        assert!(prompt + max_tokens <= N_CTX, "prompt {prompt} + output {max_tokens} over the window");
        Ok(ChatCompletionOutput::Stream(Box::new(std::iter::once(json!({"choices": [{"delta": {"content": "done"}}]})))))
    }
}

fn llm(model: &Arc<Windowed>) -> LlamaCpp {
    let model: Arc<dyn LlamaModel> = model.clone();
    LlamaCpp::new(model, "p", false, Some("qwen3.5-2b".to_string()))
}

fn tools() -> Vec<Value> {
    (0..12)
        .map(|i| {
            json!({"type": "function", "function": {
                "name": format!("tool_{i}"),
                "description": "x".repeat(400),
                "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
            }})
        })
        .collect()
}

fn call(id: &str) -> Value {
    json!({"role": "assistant", "content": "", "tool_calls": [
        {"id": id, "type": "function", "function": {"name": "tool_0", "arguments": {"query": "q"}}}
    ]})
}

fn result(id: &str, tag: &str, chars: usize) -> Value {
    json!({"role": "tool", "tool_call_id": id, "name": "tool_0", "content": format!("{tag}-head {} {tag}-tail", "r".repeat(chars))})
}

/// About 28.6k tokens of conversation: the catalog, then four rounds of
/// results, the last of them waiting for the model's next turn.
fn long_conversation() -> Vec<Value> {
    vec![
        json!({"role": "system", "content": "You carry out the user's request using the provided tools."}),
        json!({"role": "user", "content": "find the open issues and summarize them"}),
        call("call_1"),
        result("call_1", "first", 6000),
        call("call_2"),
        result("call_2", "second", 6000),
        call("call_3"),
        result("call_3", "third", 6000),
        call("call_4"),
        result("call_4", "fourth", 4000),
    ]
}

fn conversation_tokens(messages: &[Value]) -> usize {
    Value::Array(tools()).to_string().len() + Value::Array(messages.to_vec()).to_string().len()
}

#[test]
fn test_the_replayed_conversation_is_over_the_window() {
    assert!(conversation_tokens(&long_conversation()) > N_CTX, "{}", conversation_tokens(&long_conversation()));
}

#[test]
fn test_an_over_long_tool_conversation_is_shortened_and_answered() {
    let model = Arc::new(Windowed::default());
    let prompt = with_tools_and_messages(&tools(), &long_conversation());
    let reply = llm(&model).invoke(&prompt, Some(turn_max_tokens(N_CTX)), Some(true));
    assert_eq!(reply, "done");

    let (sent, max_tokens) = model.sent.lock().clone().expect("a request reached the model");
    assert_eq!(max_tokens, TURN_MAX_TOKENS, "the turn keeps its whole output budget");
    assert!(conversation_tokens(&sent) + max_tokens <= N_CTX);

    let original = long_conversation();
    // The system message, the user's request and every call go as they were.
    for i in [0, 1, 2, 4, 6, 8] {
        assert_eq!(sent[i], original[i], "message {i} changed");
    }
    // The oldest result is shortened first, keeping its head and its tail.
    let first = sent[3]["content"].as_str().unwrap();
    assert!(first.len() < 6000, "{}", first.len());
    assert!(first.starts_with("first-head") && first.ends_with("first-tail"), "{first}");
    assert!(first.contains("[context truncated to fit]"));
    // The latest round's result is the last thing shortened: here it is whole.
    assert_eq!(sent[9], original[9]);
}

#[test]
fn test_an_over_long_tool_conversation_streams_an_answer() {
    let model = Arc::new(Windowed::default());
    let prompt = with_tools_and_messages(&tools(), &long_conversation());
    let text: String = llm(&model).stream(&prompt, CallOptions::default()).map(|chunk| chunk.text).collect();
    assert_eq!(text, "done");
    let (sent, max_tokens) = model.sent.lock().clone().expect("a request reached the model");
    assert!(max_tokens >= LlamaCpp::MIN_OUTPUT_RESERVE, "only {max_tokens} tokens left to answer in");
    assert!(conversation_tokens(&sent) + max_tokens <= N_CTX);
}

#[test]
fn test_a_conversation_that_fits_goes_as_it_is() {
    let model = Arc::new(Windowed::default());
    let messages = long_conversation()[..4].to_vec();
    let reply = llm(&model).invoke(&with_tools_and_messages(&tools(), &messages), Some(512), Some(true));
    assert_eq!(reply, "done");
    let (sent, max_tokens) = model.sent.lock().clone().unwrap();
    assert_eq!(sent, messages);
    assert_eq!(max_tokens, 512);
}

#[test]
fn test_a_turn_asks_for_its_budget_whatever_the_prompt() {
    assert_eq!(turn_max_tokens(N_CTX), TURN_MAX_TOKENS);
    assert_eq!(turn_max_tokens(4096), 1024);
    assert_eq!(turn_max_tokens(0), TURN_MAX_TOKENS);
}
