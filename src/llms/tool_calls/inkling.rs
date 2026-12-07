//! Inkling 2's calls: one message per call,
//! `<|message_model|>name<|content_invoke_tool_json|>{"name": …, "args": {…}}<|end_message|>`.
//!
//! `<|content_invoke_tool_json|>` is a control token, which a generator leaves
//! out of its text; [`ToolCallParser::control_tokens`] names it so it is kept.
//! `<|message_model|>` and `<|end_message|>` stay out (`Llama::detokenize_ext`
//! writes the first as `</think>`, which the reasoning filter takes away), so
//! a call reaches this parser as `name<|content_invoke_tool_json|>{json}`.
//! Without the marker it would read `name{json}`, and the Qwen parser would
//! take the bare object for a call with no `arguments`.

use serde_json::{Map, Value};

use super::{NativeToolCall, ToolCallParser};

/// Inkling 2 tool calls.
pub struct InklingParser;

const MARK: &str = "<|content_invoke_tool_json|>";

impl ToolCallParser for InklingParser {
    /// A call whose JSON doesn't read is skipped.
    fn parse(&self, text: &str) -> Vec<NativeToolCall> {
        calls(text).into_iter().filter_map(|c| c.call).collect()
    }

    /// The calls (name, marker and JSON) go; the text around them stays.
    fn strip(&self, text: &str) -> String {
        let mut out = String::new();
        let mut from = 0;
        for c in calls(text) {
            out.push_str(&text[from..c.start]);
            from = c.end;
        }
        out.push_str(&text[from..]);
        out
    }

    fn markers(&self) -> &'static [&'static str] {
        &[MARK]
    }

    fn control_tokens(&self) -> &'static [&'static str] {
        &[MARK]
    }

    /// The call starts at the name in front of its marker.
    fn call_start(&self, text: &str, marker_at: usize) -> usize {
        name_start(text, marker_at)
    }

    /// The name comes before the marker, so a stream can't tell it from the
    /// answer until the marker comes: the end of the word being written
    /// waits while it may be the start of one of the tools' names.
    fn lead_len(&self, text: &str, names: &[String]) -> usize {
        let word = &text[name_start(text, text.len())..];
        word.char_indices()
            .map(|(i, _)| &word[i..])
            .find(|tail| names.iter().any(|name| name.starts_with(tail)))
            .map_or(0, str::len)
    }
}

/// Where the function name written in front of `at` starts.
fn name_start(text: &str, at: usize) -> usize {
    text[..at]
        .char_indices()
        .rev()
        .take_while(|(_, ch)| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-'))
        .last()
        .map_or(at, |(i, _)| i)
}

struct Found {
    /// Byte range of `name<marker>{json}` in the text.
    start: usize,
    end: usize,
    call: Option<NativeToolCall>,
}

fn calls(text: &str) -> Vec<Found> {
    let mut found = Vec::new();
    let mut search = 0;
    while let Some(at) = text[search..].find(MARK).map(|i| search + i) {
        // The function name the model wrote in front of the marker.
        let name_start = name_start(text, at);
        let prefix = text[name_start..at].trim();
        let after = at + MARK.len();
        let json_start = after + (text[after..].len() - text[after..].trim_start().len());
        let (call, end) = match first_json(&text[json_start..]) {
            Some((value, read)) => (call_from(&value, prefix), json_start + read),
            None => (None, after),
        };
        found.push(Found { start: name_start, end, call });
        search = end.max(after);
    }
    found
}

/// The JSON value `text` opens with, and its length in bytes.
fn first_json(text: &str) -> Option<(Value, usize)> {
    let mut values = serde_json::Deserializer::from_str(text).into_iter::<Value>();
    let value = values.next()?.ok()?;
    Some((value, values.byte_offset()))
}

/// `{"name": …, "args": {…}}` (or `arguments`, possibly a JSON string); the
/// name falls back to the one written before the marker.
fn call_from(value: &Value, prefix: &str) -> Option<NativeToolCall> {
    let object = value.as_object()?;
    let name = object
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|n| !n.is_empty())
        .unwrap_or(prefix);
    if name.is_empty() {
        return None;
    }
    let arguments = match object.get("args").or_else(|| object.get("arguments")) {
        Some(Value::Object(map)) => map.clone(),
        Some(Value::String(s)) => match serde_json::from_str::<Value>(s) {
            Ok(Value::Object(map)) => map,
            _ => Map::new(),
        },
        _ => Map::new(),
    };
    Some(NativeToolCall { id: None, name: name.to_string(), arguments })
}
