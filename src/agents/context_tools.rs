//! The framework's tools over what a turn carries: `image_read` and
//! `summarize`.
//!
//! Like `web_search` (see [`web_tools`](crate::agents::web_tools)) they are
//! offered to a model that calls tools and run by the chat endpoint, so the
//! model decides when the work is worth doing rather than the turn waiting
//! for it up front:
//!
//! - `image_read` reads the images attached to the turn with a vision model.
//!   Without it every image turn waited for a vision pass (a model load and a
//!   full description) before the answer model was asked anything, whatever
//!   the question needed.
//! - `summarize` sums up what the turn holds but the model can't see whole:
//!   the earlier conversation that compaction trimmed (`history`), or the
//!   coding task a client is running (`task`, from the record the client
//!   sends with the turn).  Without it compaction wrote its summary before
//!   every long turn, and a client asked for a task's summary in a request of
//!   its own once the task was over, holding up the next prompt.
//!
//! Both only describe what the turn already has, so their arguments are
//! small: the model never copies text into a call.  Neither fails: why an
//! image or a summary couldn't be had is the tool's result.

use serde_json::{json, Value};

use crate::api::model::TaskSummaryRequest;

/// The image tool's name, as the model calls it.
pub const IMAGE_READ: &str = "image_read";
/// The summary tool's name, as the model calls it.
pub const SUMMARIZE: &str = "summarize";

/// What `summarize` sums up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    /// The earlier conversation compaction trimmed from this turn.
    History,
    /// The client's task: what it asked, changed, ran and checked.
    Task,
}

impl Source {
    pub fn as_str(self) -> &'static str {
        match self {
            Source::History => "history",
            Source::Task => "task",
        }
    }
}

/// The image tool, for a turn with `images` attached.
pub fn image_read_tool(images: usize) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": IMAGE_READ,
            "description": format!(
                "Look at the {} the user attached to this message. You can't see {} yourself: this has a vision \
                 model read {} and returns what it shows (text, numbers, layout, objects), as an answer to `question`. \
                 Call it before you answer anything about the {}.",
                plural(images, "image", "images"),
                if images == 1 { "it" } else { "them" },
                if images == 1 { "it" } else { "them" },
                plural_noun(images),
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "What you need from the image: the user's question, or the detail to read (\"the error message\", \"every row of the table\")"
                    },
                },
            },
        },
    })
}

/// The summary tool, for a turn that has `sources` to sum up.
pub fn summarize_tool(sources: &[Source]) -> Value {
    let names: Vec<&str> = sources.iter().map(|s| s.as_str()).collect();
    let mut what = Vec::new();
    if sources.contains(&Source::History) {
        what.push("`history`: the earlier part of this conversation, trimmed to save context");
    }
    if sources.contains(&Source::Task) {
        what.push(
            "`task`: the task you are carrying out, from what has been changed, run and checked so far; the \
             summary is shown to the user as the task's outcome",
        );
    }
    json!({
        "type": "function",
        "function": {
            "name": SUMMARIZE,
            "description": format!("Summarize what you can't see whole. Sources: {}.", what.join("; ")),
            "parameters": {
                "type": "object",
                "properties": {
                    "source": {"type": "string", "enum": names, "description": "What to summarize"},
                },
                "required": ["source"],
            },
        },
    })
}

/// Whether `name` is one of these tools.
pub fn is_context_tool(name: &str) -> bool {
    name == IMAGE_READ || name == SUMMARIZE
}

/// What the system prompt says of these tools on offer (`ours`, the names
/// the framework runs this turn), or `None` when none is.
pub fn guidance(ours: &[String]) -> Option<String> {
    let has = |name: &str| ours.iter().any(|n| n == name);
    let mut lines = Vec::new();
    if has(IMAGE_READ) {
        lines.push(format!(
            "ATTACHED IMAGES: The user attached an image to this message. You can't see it, but you can read it: \
             call the `{IMAGE_READ}` tool with what you need from it before you answer, and answer from what it \
             returns. Never say you can't see or view images."
        ));
    }
    if has(SUMMARIZE) {
        lines.push(format!(
            "SUMMARIES: Call the `{SUMMARIZE}` tool rather than guess at what you can't see whole: with \"source\": \
             \"history\" when you need what was said or decided earlier in a conversation that was trimmed, and \
             with \"source\": \"task\" as your last step once a coding task is finished (its files given and its \
             commands run), so the user gets a summary of it. Don't repeat that summary in your answer."
        ));
    }
    if lines.is_empty() { None } else { Some(lines.join(" ")) }
}

/// What to say a call is doing, for the client's progress line.
pub fn describe(name: &str, arguments: &str) -> String {
    match name {
        IMAGE_READ => "Reading the attached image".to_string(),
        SUMMARIZE => match source(arguments) {
            Ok(Source::History) => "Summarizing the earlier conversation".to_string(),
            Ok(Source::Task) => "Summarizing the task".to_string(),
            Err(_) => "Summarizing".to_string(),
        },
        other => format!("Calling {other}"),
    }
}

/// The question an `image_read` call of `arguments` asks, or `fallback` (the
/// user's message) when it gives none.
pub fn question(arguments: &str, fallback: &str) -> String {
    serde_json::from_str::<Value>(arguments)
        .ok()
        .as_ref()
        .and_then(|a| a["question"].as_str())
        .map(str::trim)
        .filter(|q| !q.is_empty())
        .unwrap_or(fallback)
        .to_string()
}

/// The source a `summarize` call of `arguments` asks for, or what to tell
/// the model.
pub fn source(arguments: &str) -> Result<Source, String> {
    let arguments: Value = serde_json::from_str(arguments)
        .map_err(|e| format!("Error: the arguments aren't valid JSON ({e}); give {{\"source\": \"history\"}}."))?;
    match arguments["source"].as_str().map(str::trim) {
        Some("history") => Ok(Source::History),
        Some("task") => Ok(Source::Task),
        Some(other) => Err(format!("Error: no source `{other}`; give \"history\" or \"task\".")),
        None => Err("Error: no `source` given; give {\"source\": \"history\"} or {\"source\": \"task\"}.".to_string()),
    }
}

/// What goes back for an image reading: `reading` itself, or why there is
/// none.
pub fn image_result(reading: Option<String>) -> String {
    match reading.map(|r| r.trim().to_string()).filter(|r| !r.is_empty()) {
        Some(reading) => format!("The attached image, as a vision model read it:\n\n{reading}"),
        None => "The image couldn't be read: no vision model is available or it failed. Tell the user you \
                 couldn't read the image, and answer what you can without it."
            .to_string(),
    }
}

/// What goes back for a summary of `source`: `summary` itself, or why there
/// is none.  A task's summary has been shown to the user already.
pub fn summary_result(source: Source, summary: Option<&str>) -> String {
    match (source, summary.map(str::trim).filter(|s| !s.is_empty())) {
        (Source::History, Some(summary)) => format!("Summary of the earlier conversation:\n\n{summary}"),
        (Source::Task, Some(summary)) => {
            format!("Shown to the user as the task's summary:\n\n{summary}\n\nDon't repeat it; end your answer.")
        }
        (Source::History, None) => {
            "No summary of the earlier conversation could be written. Go on from what you have.".to_string()
        }
        (Source::Task, None) => "No summary could be written. End your answer as you would.".to_string(),
    }
}

/// The note left in place of the conversation compaction trimmed, for a
/// model that can call `summarize`: where the summary written inline used to
/// go.
pub fn trimmed_note(dropped: usize) -> String {
    format!(
        "[{dropped} earlier message(s) were trimmed to save context. If you need what was said or decided in them, \
         call `{SUMMARIZE}` with {{\"source\": \"history\"}}.]"
    )
}

/// The `chat.summary` event a task's summary goes to the client in.
pub fn summary_event(summary: &str) -> Value {
    json!({"object": "chat.summary", "summary": summary})
}

// ------------------------------------------------------------ the task record

/// Most of the user's request kept in the record, in characters.
pub const REQUEST_MAX_CHARS: usize = 2_000;
/// Most of the final reply kept, in characters.
pub const REPLY_MAX_CHARS: usize = 4_000;
/// Most of each command's output kept (its end), in characters.
pub const OUTPUT_MAX_CHARS: usize = 800;
/// How many commands are kept; the latest win.
pub const MAX_COMMANDS: usize = 20;
/// How many files are listed; the rest are counted.
pub const MAX_FILES: usize = 40;

/// The record the summarizer reads, each part capped; empty when the task
/// did nothing worth summarizing (no files, commands, checks or reply).
pub fn task_record(request: &TaskSummaryRequest) -> String {
    let reply = request.reply.trim();
    if request.files.is_empty() && request.commands.is_empty() && request.checks.is_empty() && reply.is_empty() {
        return String::new();
    }
    let mut out = format!("Task: {}\n", head(request.request.trim(), REQUEST_MAX_CHARS));

    if !request.files.is_empty() {
        out.push_str("\nFiles:\n");
        for file in request.files.iter().take(MAX_FILES) {
            out.push_str(&format!("- {} {} (+{} -{})\n", file.change, file.path, file.added, file.removed));
        }
        if request.files.len() > MAX_FILES {
            out.push_str(&format!("- and {} more\n", request.files.len() - MAX_FILES));
        }
    }

    if !request.commands.is_empty() {
        out.push_str("\nCommands:\n");
        let skipped = request.commands.len().saturating_sub(MAX_COMMANDS);
        if skipped > 0 {
            out.push_str(&format!("- ({skipped} earlier commands omitted)\n"));
        }
        for command in &request.commands[skipped..] {
            let status = match command.exit_code {
                Some(code) => format!("exit {code}"),
                None => "stopped".to_string(),
            };
            out.push_str(&format!("- `{}` -> {status}\n", command.command.trim()));
            let output = tail(command.output.trim(), OUTPUT_MAX_CHARS);
            if !output.is_empty() {
                for line in output.lines() {
                    out.push_str(&format!("    {line}\n"));
                }
            }
        }
    }

    if !request.checks.is_empty() {
        out.push_str("\nChecks:\n");
        for check in &request.checks {
            let result = if check.passed { "passed" } else { "failed" };
            out.push_str(&format!("- `{}`: {result}\n", check.command.trim()));
        }
    }

    if !reply.is_empty() {
        out.push_str(&format!("\nLast reply:\n{}\n", head(reply, REPLY_MAX_CHARS)));
    }
    out
}

/// The first `max` characters of `text`, marked when cut.
fn head(text: &str, max: usize) -> String {
    match text.char_indices().nth(max) {
        Some((at, _)) => format!("{}…", &text[..at]),
        None => text.to_string(),
    }
}

/// The last `max` characters of `text`, marked when cut.
fn tail(text: &str, max: usize) -> String {
    let count = text.chars().count();
    if count <= max {
        return text.to_string();
    }
    let at = text.char_indices().nth(count - max).map_or(0, |(i, _)| i);
    format!("…{}", &text[at..])
}

fn plural(n: usize, one: &str, many: &str) -> String {
    if n == 1 { one.to_string() } else { format!("{n} {many}") }
}

fn plural_noun(n: usize) -> &'static str {
    if n == 1 { "image" } else { "images" }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn name(tool: &Value) -> &str {
        tool.pointer("/function/name").and_then(Value::as_str).unwrap_or_default()
    }

    #[test]
    fn the_tools_are_named_for_their_calls() {
        assert_eq!(name(&image_read_tool(1)), IMAGE_READ);
        assert_eq!(name(&summarize_tool(&[Source::History])), SUMMARIZE);
        assert!(is_context_tool(IMAGE_READ) && is_context_tool(SUMMARIZE) && !is_context_tool("web_search"));
    }

    #[test]
    fn summarize_offers_only_the_sources_the_turn_has() {
        let history = summarize_tool(&[Source::History]);
        assert_eq!(history.pointer("/function/parameters/properties/source/enum"), Some(&json!(["history"])));
        let both = summarize_tool(&[Source::History, Source::Task]);
        assert_eq!(both.pointer("/function/parameters/properties/source/enum"), Some(&json!(["history", "task"])));
        let description = both.pointer("/function/description").and_then(Value::as_str).unwrap();
        assert!(description.contains("`task`") && description.contains("`history`"), "{description}");
    }

    #[test]
    fn a_call_gives_its_source() {
        assert_eq!(source(r#"{"source": "history"}"#), Ok(Source::History));
        assert_eq!(source(r#"{"source": " task "}"#), Ok(Source::Task));
        assert!(source(r#"{"source": "web"}"#).unwrap_err().contains("no source `web`"));
        assert!(source("{}").unwrap_err().contains("no `source` given"));
        assert!(source("{oops").unwrap_err().contains("aren't valid JSON"));
    }

    #[test]
    fn an_image_read_asks_the_users_question_unless_given_one() {
        assert_eq!(question(r#"{"question": " the error "}"#, "why?"), "the error");
        assert_eq!(question("{}", "why?"), "why?");
        assert_eq!(question("not json", "why?"), "why?");
    }

    #[test]
    fn guidance_speaks_only_of_the_tools_on_offer() {
        assert_eq!(guidance(&["web_search".to_string()]), None);
        let images = guidance(&[IMAGE_READ.to_string()]).unwrap();
        assert!(images.contains(IMAGE_READ) && !images.contains(SUMMARIZE), "{images}");
        let summaries = guidance(&[SUMMARIZE.to_string()]).unwrap();
        assert!(summaries.contains("\"history\"") && summaries.contains("\"task\""), "{summaries}");
    }

    #[test]
    fn results_say_why_there_is_nothing() {
        assert!(image_result(Some("  A login form  ".into())).ends_with("A login form"));
        assert!(image_result(Some("  ".into())).starts_with("The image couldn't be read"));
        assert!(image_result(None).starts_with("The image couldn't be read"));
        assert!(summary_result(Source::Task, Some("Added a flag")).contains("Don't repeat it"));
        assert!(summary_result(Source::History, None).starts_with("No summary"));
    }

    #[test]
    fn the_trimmed_note_points_at_the_tool() {
        let note = trimmed_note(4);
        assert!(note.starts_with("[4 earlier message(s)") && note.contains(r#"{"source": "history"}"#), "{note}");
    }
}
