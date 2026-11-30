//! Base model for all LLM classes.
//!
//! Port of `smartloop/llms/base_llm.py`.  The Python `BaseLLM` was a generic
//! LangChain `LLM` subclass; here it is a trait implemented by the local
//! llama.cpp wrapper ([`crate::llms::llama_cpp::LlamaCpp`]) and the model-host
//! handle (`crate::model_host::remote_llm::RemoteLLM`), and shared as
//! `Arc<dyn BaseLLM>`.  The LangChain plumbing it relied on (`_call`, `_stream`,
//! `invoke`, `GenerationChunk`) is hand-ported here.

use std::any::Any;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use once_cell::sync::Lazy;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::constants::SYSTEM_PROMPT;

/// `<system>…</system>`, `<user>…</user>` and `<assistant>…</assistant>`
/// (`re.DOTALL`, non-greedy).
static ROLE_TAG_PATTERNS: Lazy<[(&'static str, Regex); 3]> = Lazy::new(|| {
    [
        ("system", Regex::new(r"(?s)<system>(.*?)</system>").expect("valid regex")),
        ("user", Regex::new(r"(?s)<user>(.*?)</user>").expect("valid regex")),
        ("assistant", Regex::new(r"(?s)<assistant>(.*?)</assistant>").expect("valid regex")),
    ]
});

/// Logger name of the LLM wrappers.
const LOG_TARGET: &str = "smartloop.llms";

/// `threading.Event` used to cancel an in-flight generation between tokens.
pub type CancelEvent = Arc<AtomicBool>;

/// One chat message in the standard `{"role": ..., "content": ...}` shape.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    /// Build a message from a role and content.
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self { role: role.into(), content: content.into() }
    }
}

/// What one model call used, the same for every model behind [`BaseLLM`]:
/// token counts and the model's catalog name.  It never names the provider
/// that served a cloud model or what that provider charged.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
pub struct LlmUsage {
    /// The model as the catalog names it.
    pub model: String,
    /// Prompt tokens, including those read from a cache.
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    /// Prompt tokens served from a cache: a local model's reused KV prefix,
    /// or a provider's prompt cache.
    pub cache_read_tokens: u64,
    /// Prompt tokens written to a provider's prompt cache.
    pub cache_creation_tokens: u64,
}

impl LlmUsage {
    /// Usage from an OpenAI-style `usage` object, as llama.cpp and the cloud
    /// providers report it, for `model`.  Only token counts are read.
    pub fn from_openai(model: &str, usage: &Value) -> Self {
        let count = |pointers: &[&str]| {
            pointers.iter().find_map(|p| usage.pointer(p).and_then(Value::as_u64)).unwrap_or(0)
        };
        Self {
            model: model.to_string(),
            prompt_tokens: count(&["/prompt_tokens", "/input_tokens"]),
            completion_tokens: count(&["/completion_tokens", "/output_tokens"]),
            cache_read_tokens: count(&[
                "/prompt_tokens_details/cached_tokens",
                "/input_tokens_details/cached_tokens",
                "/cache_read_input_tokens",
            ]),
            cache_creation_tokens: count(&[
                "/prompt_tokens_details/cache_write_tokens",
                "/prompt_tokens_details/cache_creation_tokens",
                "/cache_creation_input_tokens",
            ]),
        }
    }

    /// Fold another call's usage into this one; the model is the latest's.
    pub fn add(&mut self, other: &LlmUsage) {
        if !other.model.is_empty() {
            self.model.clone_from(&other.model);
        }
        self.prompt_tokens += other.prompt_tokens;
        self.completion_tokens += other.completion_tokens;
        self.cache_read_tokens += other.cache_read_tokens;
        self.cache_creation_tokens += other.cache_creation_tokens;
    }
}

/// LangChain `GenerationChunk`: one piece of streamed text.  A stream's last
/// chunk carries the call's [`LlmUsage`], with whatever text remains (possibly
/// none).
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
pub struct GenerationChunk {
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<LlmUsage>,
}

impl GenerationChunk {
    /// A chunk of text.
    pub fn text(text: impl Into<String>) -> Self {
        Self { text: text.into(), usage: None }
    }
}


/// The per-call keyword arguments `_call`/`_stream` read (`**kwargs`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, Default, PartialEq, Eq)]
pub struct CallOptions {
    /// Cap on generated tokens; `None` uses the remaining context budget.
    pub max_tokens: Option<usize>,
    /// Force the reasoning block on/off for this call; `None` means off.
    pub thinking: Option<bool>,
}

/// One prompt of [`BaseLLM::invoke_batch`], with its own per-call options.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
pub struct BatchPrompt {
    pub prompt: String,
    pub max_tokens: Option<usize>,
    pub thinking: Option<bool>,
}

impl BatchPrompt {
    /// A prompt with default options.
    pub fn new(prompt: impl Into<String>, max_tokens: Option<usize>) -> Self {
        Self { prompt: prompt.into(), max_tokens, thinking: None }
    }
}

/// Clean an invoke reply: trim, drop a trailing `<|eot_id|>`, and report an
/// empty reply as `"No response generated"`.
pub fn clean_reply(response: &str) -> String {
    let mut cleaned = response.trim();
    if let Some(stripped) = cleaned.strip_suffix("<|eot_id|>") {
        cleaned = stripped.trim();
    }
    if cleaned.is_empty() { "No response generated".to_string() } else { cleaned.to_string() }
}

/// A stream of generated chunks.  Not `Send`: the local implementation holds
/// the per-context lock for the lifetime of the stream, so it must be drained
/// on the thread that started it.
pub type GenerationStream<'a> = Box<dyn Iterator<Item = GenerationChunk> + 'a>;

/// LLM base trait.
pub trait BaseLLM: Send + Sync {
    /// The project this LLM serves.
    fn project_id(&self) -> &str;

    /// Whether this LLM was created for training.
    fn is_training(&self) -> bool {
        false
    }

    /// Number of tokens `text` encodes to.  LLM specific.
    fn get_num_tokens(&self, text: &str) -> usize;

    /// Format the prompt for the LLM in a standardized way: a system message
    /// (`system_message` or [`SYSTEM_PROMPT`]) followed by the user prompt.
    ///
    /// Creates a standard message format that can be used across different
    /// LLM implementations, similar to llama.cpp's approach.  An empty
    /// `system_message` falls back to the default, as Python's `or` did.
    fn format_prompt(&self, prompt: &str, system_message: Option<&str>) -> Vec<ChatMessage> {
        let system = match system_message {
            Some(s) if !s.is_empty() => s,
            _ => SYSTEM_PROMPT,
        };
        // Default implementation returns messages - implementations can override.
        vec![ChatMessage::new("system", system), ChatMessage::new("user", prompt)]
    }

    /// Convert a prompt string to messages using `<system>`/`<user>`/`<assistant>`
    /// tag-based separation, merging consecutive same-role messages; with no tags
    /// the raw prompt becomes `format_prompt("user_question: {prompt}")`.
    fn create_messages_from_prompt(&self, prompt: &str) -> Vec<ChatMessage> {
        // Find all tags with their content and position, then sort by position.
        let mut all_matches: Vec<(usize, &'static str, String)> = Vec::new();
        for (role, pattern) in ROLE_TAG_PATTERNS.iter() {
            for caps in pattern.captures_iter(prompt) {
                let whole = caps.get(0).expect("group 0 always matches");
                let content = caps.get(1).map(|m| m.as_str()).unwrap_or_default().trim().to_string();
                all_matches.push((whole.start(), role, content));
            }
        }
        all_matches.sort_by_key(|(pos, _, _)| *pos);

        // Create messages from tags; only non-empty content is kept.
        let messages: Vec<ChatMessage> = all_matches
            .into_iter()
            .filter(|(_, _, content)| !content.is_empty())
            .map(|(_, role, content)| ChatMessage::new(role, content))
            .collect();

        // If no tags found, process the raw prompt as a user message.
        if messages.is_empty() {
            return self.format_prompt(&format!("user_question: {prompt}"), None);
        }

        // Merge consecutive messages with the same role so the model always
        // sees alternating user/assistant turns.
        let mut merged: Vec<ChatMessage> = Vec::with_capacity(messages.len());
        for msg in messages {
            match merged.last_mut() {
                Some(last) if last.role == msg.role => {
                    last.content = format!("{}\n{}", last.content, msg.content);
                }
                _ => merged.push(msg),
            }
        }
        merged
    }

    /// Apply the LLM-specific chat template to the standard message format.
    fn apply_chat_template(&self, messages: Vec<ChatMessage>) -> Vec<ChatMessage>;

    /// Effective context size in tokens.
    fn get_max_tokens(&self) -> usize;

    /// Device memory the loaded context holds beyond the weights (KV cache,
    /// recurrent state, compute buffer); `None` for a model that holds none
    /// here or can't tell.
    fn context_memory_bytes(&self) -> Option<u64> {
        None
    }

    /// LangChain `_call`: run the LLM on the given input.
    fn call(&self, prompt: &str, stop: Option<&[String]>, options: CallOptions) -> anyhow::Result<String>;

    /// LangChain `_stream` / `stream`: stream the LLM on the given prompt.
    ///
    /// A stream that completes ends with a chunk carrying its [`LlmUsage`];
    /// every implementation that can count reports one, so callers read
    /// usage the same way whichever model answered.
    fn stream<'a>(&'a self, prompt: &str, options: CallOptions) -> GenerationStream<'a>;

    /// Invoke the LLM once.  Never fails: an error is returned as
    /// `"Error generating response: ..."`, an empty reply as
    /// `"No response generated"`, and a trailing `<|eot_id|>` is trimmed.
    ///
    /// `max_tokens` caps generated tokens — use a small value for short
    /// classification-style calls (e.g. skill matching) to avoid runaway
    /// greedy generation when the model fails to emit a stop token.
    /// `thinking` forces the reasoning block on (`true`) or off (`false`) for
    /// this call, whatever the user's setting says; `None` leaves it alone.
    fn invoke(&self, prompt: &str, max_tokens: Option<usize>, thinking: Option<bool>) -> String {
        let options = CallOptions { max_tokens, thinking };
        match self.call(prompt, None, options) {
            Ok(response) => clean_reply(&response),
            Err(e) => {
                tracing::error!(target: LOG_TARGET, "LLM invocation failed: {e}");
                format!("Error generating response: {e}")
            }
        }
    }

    /// [`Self::invoke`] for several independent prompts, replies in order.
    ///
    /// A model that can generate several sequences at once (the in-process
    /// llama.cpp model, or the model host serving one) runs them together; by
    /// default they run one after another, so the replies are the same either
    /// way.  Once `cancelled` is set, generation stops: prompts not yet
    /// answered come back empty.
    fn invoke_batch(&self, prompts: &[BatchPrompt], cancelled: Option<CancelEvent>) -> Vec<String> {
        let is_cancelled = || cancelled.as_ref().is_some_and(|c| c.load(std::sync::atomic::Ordering::SeqCst));
        prompts
            .iter()
            .map(|p| if is_cancelled() { String::new() } else { self.invoke(&p.prompt, p.max_tokens, p.thinking) })
            .collect()
    }

    /// Whether this model calls functions natively, so a prompt may carry
    /// a tools block (see [`crate::llms::tool_calls`]).  `false` by default:
    /// a model that does not keeps the prompt-based MCP resolution.
    fn supports_native_tools(&self) -> bool {
        false
    }

    /// True when this model's chat template can reason.
    fn supports_thinking(&self) -> bool {
        false
    }

    /// The model's name as the user chose it, or `""`.
    fn model_label(&self) -> String {
        String::new()
    }

    /// The cancellation event checked between generated chunks (`_cancelled`).
    fn cancelled(&self) -> Option<CancelEvent>;

    /// Set or clear the cancellation event (`llm._cancelled = ...`).
    fn set_cancelled(&self, event: Option<CancelEvent>);

    /// Type of language model, used for logging only (`_llm_type`).
    fn llm_type(&self) -> &str;

    /// The underlying llama.cpp model when this LLM runs in-process
    /// (`llm.model` on a `LlamaCpp`); `None` for remote handles.
    fn llama_model(&self) -> Option<Arc<dyn crate::llms::llama_cpp::LlamaModel>> {
        None
    }

    /// The implementing type's short name (Python `type(llm).__name__`),
    /// used where a model has no better label to show.
    fn class_name(&self) -> &'static str {
        let full = std::any::type_name::<Self>();
        let base = full.split('<').next().unwrap_or(full);
        base.rsplit("::").next().unwrap_or(base)
    }

    /// Downcasting hook.
    fn as_any(&self) -> &dyn Any;
}
