//! The framework's tools over the project's own documents: `document_search`
//! and `document_read`.
//!
//! The pair mirrors [`web_tools`](crate::agents::web_tools): one finds the
//! passages that answer a question, the other reads a document the model has
//! the name of.  They are how a model gets at the documents: nothing retrieves
//! them ahead of it, so a project with documents wants a model that calls
//! tools, and the model looks things up when the question needs them.  A model
//! that calls none is told the documents are there and that it can't read
//! them (see [`unreachable_note`]).
//!
//! Both come back with the citations for what they returned, which the chat
//! endpoint checks against the finished answer and sends on like any other
//! source (see `api::routers::chat`).
//!
//! What is here is the tools' shape: their definitions, their arguments and
//! how a result reads.  The search itself is the model service's, which owns
//! the index (`ModelService::run_document_tool`).

use serde_json::{json, Map, Value};

/// The search tool's name, as the model calls it.
pub const DOCUMENT_SEARCH: &str = "document_search";
/// The read tool's name, as the model calls it.
pub const DOCUMENT_READ: &str = "document_read";

/// Characters of a document one `document_read` call gives back; the rest is
/// had with `start`.
pub const PAGE: usize = 12_000;
/// Document names listed in the search tool's description.
const NAMED: usize = 30;

/// Whether a project of `documents` indexed documents gets the tools.
pub fn offered_for(documents: usize) -> bool {
    documents > 0
}

/// What a model that calls no tools is told of a project's documents, added
/// to its system prompt: they are there, it can't read them, and what the
/// user can do about it.  Without it the model answers a question about a
/// file from nothing, or says there is no file.
pub const UNREACHABLE_NOTE: &str = "DOCUMENTS: The user has documents in this project, but this model can't read     them: reading documents takes a model that supports tools. If the user asks about their documents or files,     say so plainly and tell them to choose a model marked as supporting documents, then ask again. Don't guess at     what the documents say.";

/// `prompt` (the flattened turn, opening with its `<system>` block) with
/// [`UNREACHABLE_NOTE`] added to the end of that block.
pub fn unreachable_note(prompt: &str) -> String {
    match prompt.find("</system>") {
        Some(at) => format!("{}\n{}{}", &prompt[..at], UNREACHABLE_NOTE, &prompt[at..]),
        None => format!("<system>{UNREACHABLE_NOTE}</system>\n{prompt}"),
    }
}

/// The search tool, as offered to the model of a project holding `names`.
pub fn document_search_tool(names: &[String]) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": DOCUMENT_SEARCH,
            "description": format!(
                "Search the user's own documents in this project and return the passages that match, each with its \
                 document's name and pages. Use it for anything the documents may answer: what a file says, a \
                 figure, a clause, a comparison across files. {} Cite the document names you use.",
                listed(names)
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to look for, in the words the documents would use"},
                },
                "required": ["query"],
            },
        },
    })
}

/// The read tool, as offered to the model.
pub fn document_read_tool() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": DOCUMENT_READ,
            "description": format!(
                "Read one of the project's documents as text, by its name: when `{DOCUMENT_SEARCH}` shows a document \
                 matters and its passages aren't enough, or the user asks about a whole file. Gives up to {PAGE} \
                 characters; a longer document says where to go on from, with `start`."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "document": {"type": "string", "description": "The document's name, as the search or the list gives it"},
                    "start": {"type": "integer", "description": "Character to start from, for the rest of a long document; 0 by default"},
                },
                "required": ["document"],
            },
        },
    })
}

/// Both tools, as offered to the model of a project holding `names`.
pub fn definitions(names: &[String]) -> Vec<Value> {
    vec![document_search_tool(names), document_read_tool()]
}

/// Whether `name` is one of the document tools.
pub fn is_document_tool(name: &str) -> bool {
    name == DOCUMENT_SEARCH || name == DOCUMENT_READ
}

/// "The documents are: a.pdf, b.docx." for the search tool's description,
/// cut to the first [`NAMED`] with a count of the rest.
fn listed(names: &[String]) -> String {
    if names.is_empty() {
        return String::new();
    }
    let shown: Vec<&str> = names.iter().take(NAMED).map(String::as_str).collect();
    let rest = names.len().saturating_sub(shown.len());
    let more = if rest > 0 { format!(", and {rest} more") } else { String::new() };
    format!("The documents are: {}{more}.", shown.join(", "))
}

/// What the system prompt says of the document tools on offer (`ours`, the
/// names the framework runs this turn), or `None` when neither is.
///
/// As with the web: offered the definitions alone, a small model answers
/// from memory or says it has no files, so it is told outright to look.
pub fn guidance(ours: &[String]) -> Option<String> {
    let has = |name: &str| ours.iter().any(|n| n == name);
    if !has(DOCUMENT_SEARCH) {
        return None;
    }
    let mut line = format!(
        "DOCUMENTS: The user's documents are in this project and you can search them. For anything they may \
         answer, call the `{DOCUMENT_SEARCH}` tool before you answer, answer from the passages it returns, and name \
         the documents you used. Never say you can't see the user's files: search instead. Don't search for small \
         talk or for what the conversation already answers."
    );
    if has(DOCUMENT_READ) {
        line.push_str(&format!(" To read more of one document, call the `{DOCUMENT_READ}` tool with its name."));
    }
    Some(line)
}

/// What to say a call is doing, for the client's progress line.
pub fn describe(name: &str, arguments: &str) -> String {
    match name {
        DOCUMENT_SEARCH => match query(arguments) {
            Ok(q) => format!("Searching your documents for \"{q}\""),
            Err(_) => "Searching your documents".to_string(),
        },
        DOCUMENT_READ => match read_args(arguments) {
            Ok((document, _)) => format!("Reading {document}"),
            Err(_) => "Reading a document".to_string(),
        },
        other => format!("Calling {other}"),
    }
}

/// The query a search call of `arguments` asks for, or what to tell the model.
pub fn query(arguments: &str) -> Result<String, String> {
    let arguments: Value = serde_json::from_str(arguments)
        .map_err(|e| format!("Error: the arguments aren't valid JSON ({e}); give {{\"query\": \"...\"}}."))?;
    arguments["query"]
        .as_str()
        .map(str::trim)
        .filter(|q| !q.is_empty())
        .map(str::to_string)
        .ok_or_else(|| "Error: no `query` given; give {\"query\": \"...\"}.".to_string())
}

/// The document and start a read call of `arguments` asks for, or what to
/// tell the model.
pub fn read_args(arguments: &str) -> Result<(String, usize), String> {
    let arguments: Value = serde_json::from_str(arguments)
        .map_err(|e| format!("Error: the arguments aren't valid JSON ({e}); give {{\"document\": \"...\"}}."))?;
    let document = arguments["document"].as_str().map(str::trim).filter(|d| !d.is_empty());
    let Some(document) = document else {
        return Err("Error: no `document` given; give {\"document\": \"<its name>\"}.".to_string());
    };
    let start = arguments["start"].as_u64().unwrap_or(0) as usize;
    Ok((document.to_string(), start))
}

/// The document of `names` a model means by `asked`: its exact name, then the
/// name whatever its case, then the one name that contains what was asked
/// (a model often drops the extension).  `None` when nothing or more than one
/// fits.
pub fn resolve<'a>(asked: &str, names: &'a [String]) -> Option<&'a String> {
    let asked = asked.trim();
    if let Some(exact) = names.iter().find(|n| n.as_str() == asked) {
        return Some(exact);
    }
    let lower = asked.to_lowercase();
    if let Some(same) = names.iter().find(|n| n.to_lowercase() == lower) {
        return Some(same);
    }
    let mut partial = names.iter().filter(|n| n.to_lowercase().contains(&lower));
    match (partial.next(), partial.next()) {
        (Some(only), None) if !lower.is_empty() => Some(only),
        _ => None,
    }
}

/// What goes back to the model for a search of `query` that found
/// `citations`: each document's name and pages over the passages it matched
/// on (a citation's private `_chunks`, closest first).
pub fn search_result(query: &str, citations: &[Map<String, Value>]) -> String {
    let mut blocks = Vec::new();
    for citation in citations {
        let passages: Vec<&str> = citation
            .get("_chunks")
            .and_then(Value::as_array)
            .map(|chunks| chunks.iter().filter_map(Value::as_str).map(str::trim).filter(|c| !c.is_empty()).collect())
            .unwrap_or_default();
        if passages.is_empty() {
            continue;
        }
        let name = citation
            .get("document_name")
            .and_then(Value::as_str)
            .filter(|n| !n.is_empty())
            .or_else(|| citation.get("document_id").and_then(Value::as_str))
            .unwrap_or("document");
        blocks.push(format!("[{}] {name}{}\n{}", blocks.len() + 1, pages(citation), passages.join("\n\n")));
    }
    if blocks.is_empty() {
        return no_match(query);
    }
    format!(
        "Passages from the user's documents for \"{query}\":\n\n{}\n\n[Answer from these and name the documents you \
         used. Call `{DOCUMENT_READ}` with a document's name for more of it.]",
        blocks.join("\n\n")
    )
}

/// What goes back when a search of `query` matched nothing.
pub fn no_match(query: &str) -> String {
    format!("Nothing in the user's documents matches \"{query}\". Try other words, or answer without them and say so.")
}

/// " (page 3)" / " (pages 2, 5)" for a citation's pages, or nothing.
fn pages(citation: &Map<String, Value>) -> String {
    let numbers: Vec<String> = citation
        .get("page_numbers")
        .and_then(Value::as_array)
        .map(|pages| {
            pages
                .iter()
                .map(|p| match p {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                })
                .collect()
        })
        .unwrap_or_default();
    match numbers.len() {
        0 => String::new(),
        1 => format!(" (page {})", numbers[0]),
        _ => format!(" (pages {})", numbers.join(", ")),
    }
}

/// What goes back for `text`, the whole of the document `name`, read from
/// character `start`.
pub fn read_result(name: &str, start: usize, text: &str) -> String {
    let total = text.chars().count();
    if total == 0 {
        return format!("{name} has no text to read: it may still be indexing, or hold only images.");
    }
    if start >= total {
        return format!("Nothing more in {name} from character {start}: that was the whole document.");
    }
    let body: String = text.chars().skip(start).take(PAGE).collect();
    let mut out = format!("{name}\n\n{}", body.trim_end());
    if start + PAGE < total {
        out.push_str(&format!(
            "\n\n[The document goes on: call `{DOCUMENT_READ}` with \"start\": {} for the next part.]",
            start + PAGE
        ));
    }
    out
}

/// What goes back when `asked` names no one document of `names`.
pub fn unknown_document(asked: &str, names: &[String]) -> String {
    format!("There is no one document named \"{asked}\". {}", listed(names))
}

/// `result` cut to `max_chars`, saying so.
pub fn clip(result: String, max_chars: usize) -> String {
    if result.chars().count() <= max_chars {
        return result;
    }
    let kept: String = result.chars().take(max_chars).collect();
    format!("{}\n\n[Cut here to fit. Search again with narrower words for the rest.]", kept.trim_end())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names() -> Vec<String> {
        vec!["Lease 2024.pdf".to_string(), "invoice-0042.pdf".to_string(), "notes.md".to_string()]
    }

    fn citation(name: &str, pages: Value, chunks: Value) -> Map<String, Value> {
        json!({"document_id": "d1", "document_name": name, "source": "document", "page_numbers": pages, "_chunks": chunks})
            .as_object()
            .cloned()
            .unwrap()
    }

    #[test]
    fn the_tools_are_offered_to_a_project_with_documents() {
        assert!(!offered_for(0));
        assert!(offered_for(1) && offered_for(40));
    }

    #[test]
    fn a_model_that_cant_search_is_told_the_documents_are_there() {
        let prompt = unreachable_note("<system>Be helpful.</system>\n<user>what does the lease say?</user>");
        assert!(prompt.starts_with("<system>Be helpful.\nDOCUMENTS: The user has documents in this project, but"));
        assert!(prompt.contains("supports tools") && prompt.ends_with("</system>\n<user>what does the lease say?</user>"));
        assert!(unreachable_note("<user>hi</user>").starts_with("<system>DOCUMENTS: "));
    }

    #[test]
    fn the_search_tool_names_the_documents() {
        let tool = document_search_tool(&names());
        let description = tool["function"]["description"].as_str().unwrap();
        assert!(description.contains("The documents are: Lease 2024.pdf, invoice-0042.pdf, notes.md."), "{description}");
        let many: Vec<String> = (0..35).map(|i| format!("f{i}.pdf")).collect();
        let description = document_search_tool(&many)["function"]["description"].as_str().unwrap().to_string();
        assert!(description.contains("f29.pdf, and 5 more.") && !description.contains("f30.pdf"), "{description}");
        let both: Vec<String> =
            definitions(&names()).iter().map(|t| t["function"]["name"].as_str().unwrap().to_string()).collect();
        assert_eq!(both, vec![DOCUMENT_SEARCH, DOCUMENT_READ]);
    }

    #[test]
    fn a_call_gives_its_arguments() {
        assert_eq!(query(r#"{"query": " notice period "}"#), Ok("notice period".into()));
        assert!(query("{}").unwrap_err().contains("no `query` given"));
        assert_eq!(read_args(r#"{"document": "notes.md", "start": 12000}"#), Ok(("notes.md".into(), 12000)));
        assert_eq!(read_args(r#"{"document": " notes.md "}"#), Ok(("notes.md".into(), 0)));
        assert!(read_args("{oops").unwrap_err().contains("aren't valid JSON"));
        assert!(read_args(r#"{"document": ""}"#).unwrap_err().contains("no `document` given"));
    }

    #[test]
    fn a_document_is_found_by_the_name_a_model_gives() {
        let names = names();
        assert_eq!(resolve("notes.md", &names), Some(&names[2]));
        assert_eq!(resolve("LEASE 2024.PDF", &names), Some(&names[0]));
        assert_eq!(resolve("invoice-0042", &names), Some(&names[1]));
        // ".pdf" fits two, and nothing fits a name that isn't there.
        assert_eq!(resolve(".pdf", &names), None);
        assert_eq!(resolve("contract.docx", &names), None);
        assert_eq!(resolve("", &names), None);
    }

    #[test]
    fn a_search_reads_as_passages_under_their_documents() {
        let found = vec![
            citation("Lease 2024.pdf", json!([2, 5]), json!(["Notice is sixty days.", "  Rent is due on the first.  "])),
            citation("notes.md", json!([]), json!(["Call the landlord."])),
            // Retrieved, but with no passage to show: left out.
            citation("empty.pdf", json!([1]), json!([])),
        ];
        let text = search_result("notice period", &found);
        assert!(text.starts_with("Passages from the user's documents for \"notice period\":"), "{text}");
        assert!(text.contains("[1] Lease 2024.pdf (pages 2, 5)\nNotice is sixty days.\n\nRent is due on the first."), "{text}");
        assert!(text.contains("[2] notes.md\nCall the landlord."), "{text}");
        assert!(!text.contains("empty.pdf"), "{text}");
        let one = search_result("q", &[citation("a.pdf", json!(["iv"]), json!(["x"]))]);
        assert!(one.contains("[1] a.pdf (page iv)"), "{one}");
        assert!(search_result("q", &[]).starts_with("Nothing in the user's documents matches \"q\""));
    }

    #[test]
    fn a_long_document_says_where_it_goes_on() {
        let long = "é".repeat(PAGE + 10);
        let first = read_result("a.pdf", 0, &long);
        assert!(first.starts_with("a.pdf\n\n"));
        assert_eq!(first.matches('é').count(), PAGE);
        assert!(first.contains(&format!("\"start\": {PAGE}")), "{first}");
        let rest = read_result("a.pdf", PAGE, &long);
        assert_eq!(rest.matches('é').count(), 10);
        assert!(!rest.contains("goes on"));
        assert!(read_result("a.pdf", PAGE + 10, &long).contains("whole document"));
        assert!(read_result("a.pdf", 0, "").contains("no text to read"));
        assert!(!read_result("a.pdf", 0, "short").contains("goes on"));
    }

    #[test]
    fn the_model_is_told_it_can_search_the_documents() {
        let both = vec![DOCUMENT_SEARCH.to_string(), DOCUMENT_READ.to_string()];
        let told = guidance(&both).unwrap();
        assert!(told.starts_with("DOCUMENTS: ") && told.contains("`document_search`") && told.contains("`document_read`"));
        assert!(!guidance(&[DOCUMENT_SEARCH.to_string()]).unwrap().contains("document_read"));
        assert_eq!(guidance(&["web_search".to_string()]), None);
    }

    #[test]
    fn a_call_says_what_it_is_doing() {
        assert_eq!(describe(DOCUMENT_SEARCH, r#"{"query": "rent"}"#), "Searching your documents for \"rent\"");
        assert_eq!(describe(DOCUMENT_READ, r#"{"document": "notes.md"}"#), "Reading notes.md");
        assert_eq!(describe(DOCUMENT_SEARCH, "{oops"), "Searching your documents");
    }

    #[test]
    fn a_long_result_is_cut_and_says_so() {
        assert_eq!(clip("short".to_string(), 100), "short");
        let cut = clip("x".repeat(500), 100);
        assert!(cut.starts_with(&"x".repeat(100)) && cut.ends_with("for the rest.]"), "{cut}");
    }
}
