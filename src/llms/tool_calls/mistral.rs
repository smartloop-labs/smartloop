//! Mistral's calls, in both the styles the family writes:
//!
//! * `[TOOL_CALLS]name[ARGS]{json}`, once per call: Ministral 3, Mistral
//!   Small 3.2 and Devstral.  A `[CALL_ID]id` may sit between the name and
//!   `[ARGS]`;
//! * `[TOOL_CALLS][{"name": …, "arguments": {…}}]`, one array for all the
//!   calls: Mistral Nemo and the older instruct models.
//!
//! The markers are control tokens in the model's vocabulary, which a
//! generator leaves out of the text it returns; [`ToolCallParser::control_tokens`]
//! names them so the generator keeps them.  Without them a call arrives as
//! `name{json}` with nothing to tell it from prose.

use serde_json::{Map, Value};

use super::{NativeToolCall, ToolCallParser};

/// Mistral-family tool calls.
pub struct MistralParser;

const OPEN: &str = "[TOOL_CALLS]";
const ARGS: &str = "[ARGS]";
const CALL_ID: &str = "[CALL_ID]";

impl ToolCallParser for MistralParser {
    /// A call whose arguments don't read is skipped.
    fn parse(&self, text: &str) -> Vec<NativeToolCall> {
        let mut calls = Vec::new();
        let mut rest = text;
        while let Some(at) = rest.find(OPEN) {
            rest = &rest[at + OPEN.len()..];
            let (found, read) = calls_at(rest);
            calls.extend(found);
            // Past what was read, so a marker inside an argument's string is
            // not taken for the next call.
            rest = &rest[read..];
        }
        calls
    }

    /// Calls end a Mistral reply, so everything from the first one goes.
    fn strip(&self, text: &str) -> String {
        match text.find(OPEN) {
            Some(at) => text[..at].to_string(),
            None => text.to_string(),
        }
    }

    fn markers(&self) -> &'static [&'static str] {
        &[OPEN]
    }

    fn control_tokens(&self) -> &'static [&'static str] {
        &[OPEN, ARGS, CALL_ID]
    }
}

/// The calls written right after a `[TOOL_CALLS]`, and how many bytes of
/// `text` they took.
fn calls_at(text: &str) -> (Vec<NativeToolCall>, usize) {
    let start = text.len() - text.trim_start().len();
    let body = &text[start..];

    // The array style: `[{"name": …, "arguments": {…}}, …]`.
    if body.starts_with('[') && !body.starts_with(ARGS) && !body.starts_with(CALL_ID) {
        return match first_json(body) {
            Some((Value::Array(items), read)) => (items.iter().filter_map(call_from_object).collect(), start + read),
            _ => (Vec::new(), 0),
        };
    }

    // The named style: `name[ARGS]{json}`, the `[ARGS]` before any next call.
    let Some(args_at) = body.find(ARGS).filter(|&at| body.find(OPEN).is_none_or(|next| at < next)) else {
        return (Vec::new(), 0);
    };
    let (name, id) = match body[..args_at].split_once(CALL_ID) {
        Some((name, id)) => (name.trim(), Some(id.trim()).filter(|id| !id.is_empty())),
        None => (body[..args_at].trim(), None),
    };
    let after = args_at + ARGS.len();
    let Some((Value::Object(arguments), read)) = first_json(&body[after..]) else {
        return (Vec::new(), start + after);
    };
    if name.is_empty() {
        return (Vec::new(), start + after + read);
    }
    let call = NativeToolCall { id: id.map(str::to_string), name: name.to_string(), arguments };
    (vec![call], start + after + read)
}

/// The JSON value `text` opens with, and its length in bytes; whatever
/// follows it is left alone.
fn first_json(text: &str) -> Option<(Value, usize)> {
    let mut values = serde_json::Deserializer::from_str(text).into_iter::<Value>();
    let value = values.next()?.ok()?;
    Some((value, values.byte_offset()))
}

/// One `{"name", "arguments"}` entry of the array style; the arguments may be
/// a JSON string.
fn call_from_object(value: &Value) -> Option<NativeToolCall> {
    let object = value.as_object()?;
    let name = object.get("name")?.as_str()?.trim();
    if name.is_empty() {
        return None;
    }
    let arguments = match object.get("arguments") {
        Some(Value::Object(map)) => map.clone(),
        Some(Value::String(s)) => match serde_json::from_str::<Value>(s) {
            Ok(Value::Object(map)) => map,
            _ => Map::new(),
        },
        _ => Map::new(),
    };
    let id = object.get("id").and_then(Value::as_str).filter(|id| !id.is_empty()).map(str::to_string);
    Some(NativeToolCall { id, name: name.to_string(), arguments })
}
