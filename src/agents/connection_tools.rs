//! The tools of the user's connections (their MCP servers), offered to the
//! answering model.
//!
//! A model that calls tools gets them beside the framework's own (see
//! [`web_tools`](crate::agents::web_tools) and
//! [`document_tools`](crate::agents::document_tools)): it decides when a
//! question needs Linear or Notion as it decides when one needs a search,
//! calls what it needs, sees each result and goes on.  Nothing routes the
//! question to a connection ahead of it.
//!
//! Their definitions are shortened until they fit the answering model's
//! window (see [`budget`] and [`offered`]); only a turn whose model calls no
//! tools, or that they don't fit even shortened, is planned and run by the
//! orchestrator, as before.
//!
//! This module owns no transport: it names the tools, finds the one a call
//! means, and words what came back.

use serde_json::{Map, Value};

use crate::agents::mcp::mcp_agent::{format_call, Entry, MCPAgent, MIN_CATALOG_CHARS};
use crate::mcp::client::MCPToolCallResult;
use crate::workspace::workspace::MCPServer;

/// How many times in one turn the model may come back for its tools when a
/// connection's are among them: a lookup, the action it was for, and a
/// follow-up or two ("find Chris, find the team, file the issue").
pub const MAX_ROUNDS: usize = 6;

/// The longest name a function may have.
const MAX_NAME: usize = 64;

/// The connections' tools as one turn offers them.
#[derive(Debug, Clone, Default)]
pub struct Offered {
    /// The definitions, as the model is shown them.
    pub tools: Vec<Value>,
    /// The name each was given, parallel to `tools`.
    pub names: Vec<String>,
    entries: Vec<Entry>,
}

impl Offered {
    /// The server's id, its name and the tool's own name for the call the
    /// model made as `name`.
    pub fn target(&self, name: &str) -> Option<(&str, &str, &str)> {
        let entry = &self.entries[MCPAgent::native_entry(name, &self.names, &self.entries)?];
        Some((entry.server_id.as_str(), entry.server_name.as_str(), entry.tool_name.as_str()))
    }
}

/// The room a model with an `n_ctx`-token window has for the connections'
/// definitions, in characters: a quarter of the window.  The turn carries the
/// conversation and each call's result as well, so it is less than a tool
/// step of its own takes.
pub fn budget(n_ctx: usize) -> usize {
    // ~3.5 characters a token, for names and prose alike.
    MIN_CATALOG_CHARS.max((n_ctx as f64 / 4.0 * 3.5) as usize)
}

/// The tools of `servers` to offer, or `None` when there are none or they
/// need more than `budget` characters.  A tool named as one of `reserved`
/// (the framework's own) is offered under its server's name.
pub fn offered(agent: &MCPAgent, servers: &[MCPServer], reserved: &[String], budget: usize) -> Option<Offered> {
    let entries = agent.catalog(servers);
    if entries.is_empty() {
        return None;
    }
    let (mut tools, mut names) = agent.native_tools(&entries);
    for at in 0..names.len() {
        if !reserved.contains(&names[at]) {
            continue;
        }
        let base: String = format!("{}__{}", entries[at].server_name, entries[at].tool_name)
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
            .take(MAX_NAME - 3)
            .collect();
        let mut name = base.clone();
        let mut n = 2;
        while names.contains(&name) || reserved.contains(&name) {
            name = format!("{base}_{n}");
            n += 1;
        }
        if let Some(slot) = tools[at].pointer_mut("/function/name") {
            *slot = Value::String(name.clone());
        }
        names[at] = name;
    }
    // Shortened until they fit: the model decides when to call a connection,
    // as it decides when to search the web or the documents, so it keeps its
    // tools at a size its window takes rather than losing them to the planner.
    let full = size(&tools);
    let mut last = full;
    for fit in [Fit::Whole, Fit::Brief, Fit::Bare] {
        let shaped: Vec<Value> = tools.iter().map(|tool| shorten(tool, fit)).collect();
        last = size(&shaped);
        if last <= budget {
            if fit != Fit::Whole {
                tracing::info!(
                    target: "smartloop.agents.connection_tools",
                    "[connections] {} tool definition(s) shortened ({fit:?}) from {full} to {last} chars to fit the {budget} this model has room for",
                    shaped.len(),
                );
            }
            return Some(Offered { tools: shaped, names, entries });
        }
    }
    tracing::info!(
        target: "smartloop.agents.connection_tools",
        "[connections] {} tool definition(s) need {last} chars even shortened, over the {budget} this model has room for: left to the planner",
        tools.len(),
    );
    None
}

/// How much of a definition is kept to fit the window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Fit {
    /// As the server describes it.
    Whole,
    /// The description cut to its gist, and an optional argument's
    /// description dropped: its name and type are what a call needs.
    Brief,
    /// The gist only, and only the required arguments: the tool applies its
    /// own defaults to the rest.
    Bare,
}

/// The longest description a [`Fit::Brief`] tool keeps.
const BRIEF_DESCRIPTION: usize = 200;
/// The longest description a [`Fit::Bare`] tool keeps.
const BARE_DESCRIPTION: usize = 100;
/// The longest description a required argument keeps when shortened.
const BRIEF_ARGUMENT: usize = 80;

fn size(tools: &[Value]) -> usize {
    tools.iter().map(|t| t.to_string().chars().count()).sum()
}

/// `tool` with as much of its definition as `fit` keeps.
fn shorten(tool: &Value, fit: Fit) -> Value {
    let mut tool = tool.clone();
    if fit == Fit::Whole {
        return tool;
    }
    let limit = if fit == Fit::Bare { BARE_DESCRIPTION } else { BRIEF_DESCRIPTION };
    if let Some(Value::String(description)) = tool.pointer_mut("/function/description") {
        *description = MCPAgent::trim(description, limit);
    }
    let Some(Value::Object(parameters)) = tool.pointer_mut("/function/parameters") else {
        return tool;
    };
    let required: Vec<String> = parameters
        .get("required")
        .and_then(Value::as_array)
        .map(|names| names.iter().filter_map(Value::as_str).map(str::to_string).collect())
        .unwrap_or_default();
    if let Some(Value::Object(properties)) = parameters.get_mut("properties") {
        if fit == Fit::Bare {
            properties.retain(|name, _| required.contains(name));
        }
        for (name, property) in properties.iter_mut() {
            let Value::Object(property) = property else { continue };
            if !required.contains(name) {
                property.remove("description");
            } else if let Some(Value::String(description)) = property.get_mut("description") {
                *description = MCPAgent::trim(description, BRIEF_ARGUMENT);
            }
        }
    }
    tool
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn save_issue() -> Value {
        json!({
            "type": "function",
            "function": {
                "name": "save_issue",
                "description": format!("[Linear] Create or update an issue. {}", "Long guidance. ".repeat(60)),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string", "description": "The issue's title. ".repeat(20)},
                        "team": {"type": "string", "description": "Team name or key"},
                        "assignee": {"type": "string", "description": "Who to assign it to. ".repeat(10)},
                    },
                    "required": ["title", "team"],
                },
            },
        })
    }

    #[test]
    fn whole_keeps_the_definition() {
        assert_eq!(shorten(&save_issue(), Fit::Whole), save_issue());
    }

    #[test]
    fn brief_trims_descriptions_and_keeps_every_argument() {
        let tool = shorten(&save_issue(), Fit::Brief);
        let function = &tool["function"];
        assert!(function["description"].as_str().unwrap().chars().count() <= BRIEF_DESCRIPTION + 1);
        let properties = function["parameters"]["properties"].as_object().unwrap();
        assert_eq!(properties.len(), 3);
        assert!(properties["title"]["description"].as_str().unwrap().chars().count() <= BRIEF_ARGUMENT + 1);
        assert_eq!(properties["team"]["description"], "Team name or key");
        assert!(properties["assignee"].get("description").is_none());
        assert_eq!(properties["assignee"]["type"], "string");
        assert!(size(&[tool.clone()]) < size(&[save_issue()]));
    }

    #[test]
    fn bare_keeps_only_the_required_arguments() {
        let tool = shorten(&save_issue(), Fit::Bare);
        let properties = tool["function"]["parameters"]["properties"].as_object().unwrap();
        let mut kept: Vec<&str> = properties.keys().map(String::as_str).collect();
        kept.sort();
        assert_eq!(kept, ["team", "title"]);
        assert_eq!(tool["function"]["parameters"]["required"], json!(["title", "team"]));
        assert!(size(&[tool]) < size(&[shorten(&save_issue(), Fit::Brief)]));
    }
}

/// What the system prompt says of the connections' tools when `count` of
/// them are on offer.
pub fn guidance(count: usize) -> Option<String> {
    (count > 0).then(|| {
        "CONNECTIONS: You have tools from the apps the user has connected. When the request is about something \
         that lives in one of them, or asks you to do something there, call its tools: look up what an action \
         needs before you act (find a person's id before assigning them; find the team before creating an issue \
         in it), one step at a time. Take ids, keys and URLs only from tool results or the request, never invent \
         them, and fill an optional argument only when the request states or clearly implies its value. When you \
         are done, say what you did, with the identifier or link of anything you created or changed, or what was \
         missing. Never say you can't reach the user's apps: call the tools."
            .to_string()
    })
}

/// The arguments of a call, as the model wrote them (a JSON object, as text).
pub fn arguments(text: &str) -> Result<Map<String, Value>, String> {
    if text.trim().is_empty() {
        return Ok(Map::new());
    }
    match serde_json::from_str::<Value>(text) {
        Ok(Value::Object(map)) => Ok(map),
        Ok(Value::Null) => Ok(Map::new()),
        _ => Err("Error: the arguments aren't a JSON object.".to_string()),
    }
}

/// What to say a call is doing, for the client's progress line.
pub fn describe(server_name: &str, tool_name: &str, arguments: &Map<String, Value>) -> String {
    format!("Calling {}", format_call(server_name, tool_name, arguments))
}

/// What a call returned, as the model reads it: the text the tool gave, or
/// why there is none, in the tool's own words where it gave any, so the next
/// call can put it right.
pub fn result_text(result: &MCPToolCallResult) -> String {
    let said = result
        .content
        .as_deref()
        .unwrap_or(&[])
        .iter()
        .map(|block| match block {
            Value::Object(o) => match o.get("text") {
                Some(Value::String(text)) => text.clone(),
                Some(other) => other.to_string(),
                None => String::new(),
            },
            Value::String(text) => text.clone(),
            other => other.to_string(),
        })
        .filter(|text| !text.trim().is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    let said = said.trim();
    if result.success && !result.is_error {
        return if said.is_empty() { "The tool returned nothing.".to_string() } else { said.to_string() };
    }
    let why = if !said.is_empty() {
        said
    } else {
        result.error.as_deref().map(str::trim).filter(|e| !e.is_empty()).unwrap_or("the tool returned nothing")
    };
    format!("Error: {why}")
}
