//! Client tools: a coding client (docent) sends its own `bash` with the turn
//! and runs the calls itself.  Smartloop offers the tools to any response
//! model that calls functions natively, streams back the calls it makes, and takes
//! the results on the same turn without re-planning it.

use std::sync::Arc;

use futures::StreamExt;
use serde_json::{json, Value};
use serial_test::serial;

use smartloop::api::model::chat::{ChatCompletionRequest, ChatMessage, Role};
use parking_lot::Mutex;
use smartloop::agents::{document_tools, image_tools, web_tools};
use smartloop::api::routers::chat::{
    merge_citations, reply_tool_calls, split_tool_rounds, stream_chunks, streamable_end, writing_call, ChatService, CitationDict,
    DRAWING_ROUNDS, MAX_FRAMEWORK_TOOL_ROUNDS,
};
use smartloop::model::spec::MODEL_SPECS;
use smartloop::llms::base_llm::{GenerationChunk, LlmUsage};

use crate::shared::api_chat::{chunk, FakeChatService};

/// Publish the catalog rows these tests answer with (the registry is
/// process-wide, so the names are their own).
fn publish_models() {
    let rows = [
        json!({"name": "ct-cloud", "type": "remote", "capabilities": ["text", "tools"]}),
        json!({"name": "ct-small", "type": "local", "model_id": "Org/ct-small", "param_size_b": 4.0}),
        json!({"name": "ct-large", "type": "local", "model_id": "Org/ct-large", "param_size_b": 27.0}),
    ]
    .map(|v| v.as_object().unwrap().clone());
    MODEL_SPECS.hydrate(&rows);
}

fn bash_tool() -> Value {
    json!({"type": "function", "function": {"name": "bash", "parameters": {
        "type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}})
}

fn message(role: Role, content: &str) -> ChatMessage {
    ChatMessage { role, content: Some(content.to_string()), ..Default::default() }
}

fn first_turn() -> ChatCompletionRequest {
    ChatCompletionRequest {
        model: "sl-mini".to_string(),
        messages: vec![message(Role::User, "list the project files")],
        session_id: Some("s1".to_string()),
        stream: true,
        tools: Some(vec![bash_tool()]),
        ..ChatCompletionRequest::default()
    }
}

/// The first turn plus one round: the model called `bash`, the client ran it.
fn second_round() -> ChatCompletionRequest {
    let mut request = first_turn();
    request.messages.push(ChatMessage {
        role: Role::Assistant,
        content: Some("Let me look.".to_string()),
        tool_calls: Some(vec![json!({"id": "call_0", "type": "function",
            "function": {"name": "bash", "arguments": "{\"command\":\"ls\"}"}})]),
        ..Default::default()
    });
    request.messages.push(ChatMessage {
        role: Role::Tool,
        content: Some("exit 0\nCargo.toml\nsrc".to_string()),
        tool_call_id: Some("call_0".to_string()),
        ..Default::default()
    });
    request
}

/// A service whose response model is `label`, calling tools natively or not,
/// that streams a tools turn's `reply` in pieces of 7 characters (recording
/// its prompt in `prompts`) and answers a plain turn with "plain".
fn service(label: &str, native_tools: bool, reply: &str) -> (Arc<FakeChatService>, Arc<Mutex<Vec<String>>>) {
    publish_models();
    let prompts: Arc<Mutex<Vec<String>>> = Arc::default();
    let (seen, reply) = (prompts.clone(), reply.to_string());
    let svc = Arc::new(FakeChatService::with_stream(move |prompt, _| {
        if !prompt.starts_with("<slp_tools>") {
            return Box::new(vec![Ok(chunk("plain"))].into_iter());
        }
        seen.lock().push(prompt.to_string());
        let pieces: Vec<_> = reply.chars().collect::<Vec<_>>().chunks(7).map(|c| Ok(chunk(&c.iter().collect::<String>()))).collect();
        Box::new(pieces.into_iter())
    }));
    *svc.device.label.lock() = Some(label.to_string());
    *svc.device.native_tools.lock() = native_tools;
    (svc, prompts)
}

async fn run(request: ChatCompletionRequest, svc: &Arc<FakeChatService>) -> Vec<Value> {
    let events: Vec<String> = stream_chunks(request, svc.clone() as Arc<dyn ChatService>).collect().await;
    events
        .iter()
        .filter_map(|e| e.strip_prefix("data: "))
        .filter_map(|e| serde_json::from_str(e.trim()).ok())
        .collect()
}

fn deltas(events: &[Value]) -> Vec<&Value> {
    events.iter().filter_map(|e| e.pointer("/choices/0/delta")).collect()
}

fn text(events: &[Value]) -> String {
    deltas(events).iter().filter_map(|d| d["content"].as_str()).collect()
}

fn finish(events: &[Value]) -> Option<String> {
    events.iter().filter_map(|e| e.pointer("/choices/0/finish_reason")?.as_str().map(str::to_string)).last()
}

fn tool_calls(events: &[Value]) -> Vec<Value> {
    deltas(events).iter().filter_map(|d| d["tool_calls"].as_array()).flatten().cloned().collect()
}

#[test]
fn test_a_request_without_tool_rounds_is_left_whole() {
    let (request, rounds) = split_tool_rounds(first_turn());
    assert_eq!(request.messages.len(), 1);
    assert!(rounds.is_empty());
}

#[test]
fn test_tool_rounds_become_openai_messages() {
    let (request, rounds) = split_tool_rounds(second_round());
    assert_eq!(request.messages.len(), 1, "the rounds leave the flattened turn");
    assert_eq!(rounds[0]["role"], "assistant");
    // Arguments as an object, for a local chat template.
    assert_eq!(rounds[0]["tool_calls"][0]["function"]["arguments"], json!({"command": "ls"}));
    assert_eq!(rounds[1], json!({"role": "tool", "tool_call_id": "call_0", "name": "bash",
        "content": "exit 0\nCargo.toml\nsrc"}));
}

#[test]
fn test_a_reply_splits_into_text_and_openai_calls() {
    let (text, calls) =
        reply_tool_calls("Let me look.\n<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"ls\"}}\n</tool_call>");
    assert_eq!(text, "Let me look.");
    assert_eq!(calls, vec![json!({"index": 0, "id": "call_0", "type": "function",
        "function": {"name": "bash", "arguments": "{\"command\":\"ls\"}"}})]);

    let (text, calls) = reply_tool_calls("All done.");
    assert_eq!(text, "All done.");
    assert!(calls.is_empty());
}

#[tokio::test]
#[serial]
async fn test_a_cloud_model_gets_the_tools_and_its_calls_stream_back() {
    let (svc, prompts) = service("ct-cloud", true,
        "Let me look.\n<tool_call>{\"name\": \"bash\", \"arguments\": {\"command\": \"ls\", \"id\": 1}}</tool_call>");
    let events = run(first_turn(), &svc).await;

    // Streamed in pieces, the markup never shown.
    assert!(deltas(&events).iter().filter(|d| d["content"].is_string()).count() > 1, "streamed, not in one piece");
    assert_eq!(text(&events).trim_end(), "Let me look.");
    assert!(!text(&events).contains('<'));
    let calls = tool_calls(&events);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["function"]["name"], "bash");
    assert_eq!(finish(&events).as_deref(), Some("tool_calls"));

    let prompts = prompts.lock().clone();
    assert!(prompts[0].starts_with("<slp_tools>"), "the tools ride with the prompt");
    assert_eq!(svc.orchestrate_calls.lock().len(), 1, "the first round is planned as usual");
    // The turn isn't over: only the user's message is stored so far.
    let writes = svc.session_writes.lock().clone();
    assert_eq!(writes.iter().map(|w| w.1.as_str()).collect::<Vec<_>>(), vec!["user"]);
}

#[tokio::test]
#[serial]
async fn test_a_tool_result_continues_the_turn_without_replanning() {
    let (svc, prompts) = service("ct-large", true, "There are two entries: Cargo.toml and src.");
    let events = run(second_round(), &svc).await;

    assert_eq!(text(&events), "There are two entries: Cargo.toml and src.");
    assert!(tool_calls(&events).is_empty());
    assert_eq!(finish(&events).as_deref(), Some("stop"));
    assert!(svc.orchestrate_calls.lock().is_empty(), "a tool round isn't re-planned");

    let prompt = prompts.lock()[0].clone();
    assert!(prompt.contains("\"tool_call_id\":\"call_0\""), "the result reaches the model");
    // The answer completes the turn; the user's message was stored with
    // the first round.
    let writes = svc.session_writes.lock().clone();
    assert_eq!(writes.iter().map(|w| w.1.as_str()).collect::<Vec<_>>(), vec!["assistant"]);
}

#[tokio::test]
#[serial]
async fn test_a_small_local_model_that_calls_tools_is_offered_them() {
    let (svc, prompts) = service("ct-small", true, "unused");
    run(first_turn(), &svc).await;

    assert_eq!(prompts.lock().len(), 1, "tools offered to a 4B model that takes them");
}

#[tokio::test]
#[serial]
async fn test_a_model_without_native_tools_answers_without_them() {
    let (svc, _) = service("ct-cloud", false, "unused");
    let events = run(first_turn(), &svc).await;

    assert_eq!(text(&events), "plain");
    assert!(tool_calls(&events).is_empty());
}

#[test]
fn test_markup_and_a_tail_that_may_start_it_are_held_back() {
    let none: &[String] = &[];
    assert_eq!(streamable_end("Let me look.", none), 12);
    assert_eq!(streamable_end("Let me look.\n<tool_call>{", none), 13);
    assert_eq!(streamable_end("Let me look.\n<too", none), 13, "may be the start of <tool_call>");
    assert_eq!(streamable_end("a < b", none), 5, "a plain < is shown");
    assert_eq!(streamable_end("x<function=bash>", none), 1);
    // Inkling writes the tool's name before its marker: a call hides from
    // its name, and the end of a word waits while it may start one.
    let names: Vec<String> = ["web_search", "web_fetch"].iter().map(|n| n.to_string()).collect();
    assert_eq!(streamable_end("Let me look it up", &names), 17, "not the start of a tool's name");
    assert_eq!(streamable_end("Let me look it up", none), 17);
    assert_eq!(streamable_end("Searching.web_se", &names), 10);
    assert_eq!(streamable_end("Searching.web_search<|content_invoke_tool_json|>{\"name\"", &names), 10);
    assert_eq!(streamable_end("web_search<|content_inv", &names), 0);
    assert_eq!(streamable_end("web_search", &names), 0);
    assert_eq!(streamable_end("I'll w", &names), 5, "w may start web_search");
}

#[test]
fn test_a_quiet_reply_says_which_call_it_is_writing() {
    let names: Vec<String> = ["web_search", "web_fetch", "image_create"].iter().map(|n| n.to_string()).collect();
    assert_eq!(writing_call("Let me draw it. image_create", &names), None, "no call yet");
    assert_eq!(writing_call("<tool_call>\n{\"na", &names), None, "no name yet");
    assert_eq!(
        writing_call("Sure.\n<tool_call>\n{\"name\": \"image_create\", \"arguments\": {\"svg\": \"<svg", &names).as_deref(),
        Some("Drawing the image…")
    );
    assert_eq!(
        writing_call("<tool_call>{\"name\": \"web_fetch\", \"arguments\": {\"url\": \"x/web_search", &names).as_deref(),
        Some("Preparing web_fetch…")
    );
    assert_eq!(writing_call("[TOOL_CALLS]image_create[ARGS]{", &names).as_deref(), Some("Drawing the image…"));
}

/// A model answering without the tools that writes a call in its own markup
/// anyway: the client gets it as `tool_calls`, never the markup.
async fn written_call(reply: &'static str) -> Vec<Value> {
    publish_models();
    let svc = Arc::new(FakeChatService::with_stream(move |_, _| {
        let pieces: Vec<_> = reply.chars().collect::<Vec<_>>().chunks(5).map(|c| Ok(chunk(&c.iter().collect::<String>()))).collect();
        Box::new(pieces.into_iter())
    }));
    *svc.device.label.lock() = Some("ct-cloud".to_string());
    *svc.device.native_tools.lock() = false;
    run(first_turn(), &svc).await
}

#[tokio::test]
#[serial]
async fn test_a_gemma_call_written_without_tools_comes_back_as_tool_calls() {
    let events = written_call("Let me look.\n<|tool_call>call:bash{command:<|\"|>git status<|\"|>}<tool_call|>").await;

    assert_eq!(text(&events).trim(), "Let me look.");
    let calls = tool_calls(&events);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["function"]["name"], "bash");
    assert_eq!(calls[0]["function"]["arguments"], r#"{"command":"git status"}"#);
    assert_eq!(finish(&events).as_deref(), Some("tool_calls"));
}

#[tokio::test]
#[serial]
async fn test_text_that_only_looks_like_a_call_still_shows() {
    let events = written_call("Use the <function= syntax.").await;

    assert_eq!(text(&events), "Use the <function= syntax.");
    assert!(tool_calls(&events).is_empty());
    assert_eq!(finish(&events).as_deref(), Some("stop"));
}

// ------------------------------------------------- the framework's own tools

const SEARCH_CALL: &str =
    "Let me check.\n<tool_call>{\"name\": \"web_search\", \"arguments\": {\"query\": \"rust 2024 edition\"}}</tool_call>";

/// A service offering the framework's tools whose model answers each round of
/// a tools turn with the next of `replies`, recording its prompts.
fn rounds(replies: &[&str]) -> (Arc<FakeChatService>, Arc<Mutex<Vec<String>>>) {
    publish_models();
    let prompts: Arc<Mutex<Vec<String>>> = Arc::default();
    let seen = prompts.clone();
    let replies: Vec<String> = replies.iter().map(|r| r.to_string()).collect();
    let svc = Arc::new(FakeChatService::with_stream(move |prompt, _| {
        if !prompt.starts_with("<slp_tools>") {
            return Box::new(vec![Ok(chunk("plain"))].into_iter());
        }
        let mut seen = seen.lock();
        let reply = replies[seen.len().min(replies.len() - 1)].clone();
        seen.push(prompt.to_string());
        Box::new(vec![Ok(chunk(&reply))].into_iter())
    }));
    *svc.device.label.lock() = Some("ct-cloud".to_string());
    *svc.device.native_tools.lock() = true;
    *svc.framework_tools.lock() = web_tools::definitions();
    (svc, prompts)
}

fn statuses(events: &[Value]) -> Vec<String> {
    events
        .iter()
        .filter(|e| e["object"] == "chat.status")
        .filter_map(|e| e["message"].as_str().map(str::to_string))
        .collect()
}

/// A turn from a client with no tools of its own.
fn plain_turn() -> ChatCompletionRequest {
    ChatCompletionRequest { tools: None, ..first_turn() }
}

#[tokio::test]
#[serial]
async fn test_the_framework_runs_its_own_tool_and_the_turn_goes_on() {
    let (svc, prompts) = rounds(&[SEARCH_CALL, "The 2024 edition is stable."]);
    let events = run(plain_turn(), &svc).await;

    // The call never reaches the client: it was run here, and the model
    // answered with the result in the same response.
    assert!(tool_calls(&events).is_empty(), "the framework's call is not the client's to run");
    assert_eq!(finish(&events).as_deref(), Some("stop"));
    assert_eq!(text(&events), "Let me check.\n\nThe 2024 edition is stable.");
    assert_eq!(
        svc.framework_tool_calls.lock().clone(),
        vec![("web_search".to_string(), "{\"query\":\"rust 2024 edition\"}".to_string())]
    );

    // What it is doing is said as it happens.
    let said = statuses(&events);
    assert!(said.iter().any(|m| m == "Searching the web for \"rust 2024 edition\""), "{said:?}");
    assert!(said.iter().any(|m| m == "Reading example.com"), "{said:?}");

    // The second round carries the call and its result to the model.
    let prompts = prompts.lock().clone();
    assert_eq!(prompts.len(), 2);
    assert!(prompts[0].contains("web_search") && prompts[0].contains("web_fetch"), "both tools are offered");
    assert!(prompts[0].contains("WEB: You can search the web."), "and the model is told it can use them");
    assert!(prompts[1].contains("result of web_search"), "{}", prompts[1]);

    // One turn in the session: the user's message, then all the model said.
    let writes = svc.session_writes.lock().clone();
    assert_eq!(writes.iter().map(|w| w.1.as_str()).collect::<Vec<_>>(), vec!["user", "assistant"]);
    assert_eq!(writes[1].2, "Let me check.\n\nThe 2024 edition is stable.");
}

#[tokio::test]
#[serial]
async fn test_a_client_extends_the_frameworks_tools_with_its_own() {
    // docent's `bash` rides beside the framework's tools; its call goes back
    // to the client, as before.
    let (svc, prompts) = rounds(&["<tool_call>{\"name\": \"bash\", \"arguments\": {\"command\": \"ls\"}}</tool_call>"]);
    let events = run(first_turn(), &svc).await;

    let prompt = prompts.lock()[0].clone();
    assert!(prompt.contains("bash") && prompt.contains("web_search"), "the client's tool and the framework's");
    let calls = tool_calls(&events);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["function"]["name"], "bash");
    assert_eq!(finish(&events).as_deref(), Some("tool_calls"));
    assert!(svc.framework_tool_calls.lock().is_empty());
}

#[tokio::test]
#[serial]
async fn test_a_client_that_sends_a_tool_of_the_same_name_runs_it_itself() {
    let (svc, _) = rounds(&[SEARCH_CALL]);
    let mut request = first_turn();
    request.tools = Some(vec![json!({"type": "function", "function": {"name": "web_search", "parameters": {
        "type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}})]);
    let events = run(request, &svc).await;

    let calls = tool_calls(&events);
    assert_eq!(calls.len(), 1, "the client's own web_search comes back to it");
    assert_eq!(calls[0]["function"]["name"], "web_search");
    assert_eq!(finish(&events).as_deref(), Some("tool_calls"));
    assert!(svc.framework_tool_calls.lock().is_empty(), "the framework does not run a tool the client replaced");
}

#[tokio::test]
#[serial]
async fn test_a_model_that_keeps_searching_is_made_to_answer() {
    // It never stops calling: past the limit the framework's tools are
    // withdrawn and it is asked to answer, and the turn ends there instead of
    // going round until the window is full.
    let (svc, prompts) = rounds(&[SEARCH_CALL]);
    let events = run(plain_turn(), &svc).await;

    assert_eq!(finish(&events).as_deref(), Some("stop"));
    assert!(tool_calls(&events).is_empty(), "nothing is handed to a client with no tools");
    assert_eq!(svc.framework_tool_calls.lock().len(), MAX_FRAMEWORK_TOOL_ROUNDS);
    let prompts = prompts.lock().clone();
    assert_eq!(prompts.len(), MAX_FRAMEWORK_TOOL_ROUNDS + 1);
    let last = prompts.last().unwrap();
    assert!(last.starts_with("<slp_tools>[]"), "no tool is offered on the closing round");
    assert!(last.contains("Answer my question now"), "{last}");
}

#[tokio::test]
#[serial]
async fn test_lookups_with_no_answer_say_so() {
    // Calls and nothing else, every round: the client still gets an answer
    // to show, not an empty one.
    let (svc, _) = rounds(&["<tool_call>{\"name\": \"web_search\", \"arguments\": {\"query\": \"x\"}}</tool_call>"]);
    let events = run(plain_turn(), &svc).await;
    assert_eq!(finish(&events).as_deref(), Some("stop"));
    assert!(text(&events).contains("couldn't put an answer together"), "{}", text(&events));
}

#[tokio::test]
#[serial]
async fn test_a_tool_nobody_offered_is_answered_here_not_sent_to_the_client() {
    // The model makes up a tool. A client with no tools has nothing to run
    // it with, so the error goes back to the model and the turn goes on.
    let (svc, prompts) = rounds(&[
        "<tool_call>{\"name\": \"browse\", \"arguments\": {\"url\": \"https://a.b\"}}</tool_call>",
        "Here is the answer.",
    ]);
    let events = run(plain_turn(), &svc).await;

    assert!(tool_calls(&events).is_empty());
    assert_eq!(finish(&events).as_deref(), Some("stop"));
    assert_eq!(text(&events), "Here is the answer.");
    assert!(svc.framework_tool_calls.lock().is_empty());
    assert!(prompts.lock()[1].contains("there is no `browse` tool"), "{}", prompts.lock()[1]);
}

#[tokio::test]
#[serial]
async fn test_no_framework_tools_leaves_a_plain_turn_as_it_was() {
    // A service with no tools of its own to offer: a client with none
    // either gets the ordinary answer.
    let (svc, prompts) = rounds(&["unused"]);
    svc.framework_tools.lock().clear();
    let events = run(plain_turn(), &svc).await;

    assert_eq!(text(&events), "plain");
    assert!(prompts.lock().is_empty(), "no tools turn was run");
}

// ------------------------------------------------- the project's documents

const DOCUMENT_CALL: &str =
    "<tool_call>{\"name\": \"document_search\", \"arguments\": {\"query\": \"notice period\"}}</tool_call>";

fn document_citation(id: &str, name: &str, pages: Value) -> CitationDict {
    json!({"document_id": id, "document_name": name, "source": "document", "page_numbers": pages})
        .as_object()
        .cloned()
        .unwrap()
}

/// [`rounds`], for a project with enough documents that the model searches
/// them: the document tools are offered beside the web's.
fn document_rounds(replies: &[&str]) -> (Arc<FakeChatService>, Arc<Mutex<Vec<String>>>) {
    let (svc, prompts) = rounds(replies);
    let names = vec!["Lease 2024.pdf".to_string(), "notes.md".to_string()];
    svc.framework_tools.lock().extend(document_tools::definitions(&names));
    *svc.framework_tool_citations.lock() = vec![document_citation("d1", "Lease 2024.pdf", json!([2]))];
    (svc, prompts)
}

#[tokio::test]
#[serial]
async fn test_the_model_searches_the_documents_and_the_answer_cites_them() {
    let (svc, prompts) = document_rounds(&[DOCUMENT_CALL, "Notice is sixty days (Lease 2024.pdf)."]);
    let events = run(plain_turn(), &svc).await;

    assert_eq!(
        svc.framework_tool_calls.lock().clone(),
        vec![("document_search".to_string(), "{\"query\":\"notice period\"}".to_string())]
    );
    assert_eq!(text(&events), "Notice is sixty days (Lease 2024.pdf).");
    let said = statuses(&events);
    assert!(said.iter().any(|m| m == "Searching your documents for \"notice period\""), "{said:?}");

    // The model is offered both tools, told to use them, and shown the names.
    let prompts = prompts.lock().clone();
    assert!(prompts[0].contains("document_search") && prompts[0].contains("document_read"), "{}", prompts[0]);
    assert!(prompts[0].contains("DOCUMENTS: The user's documents are in this project"), "{}", prompts[0]);
    assert!(prompts[0].contains("The documents are: Lease 2024.pdf, notes.md."), "{}", prompts[0]);
    assert!(prompts[1].contains("result of document_search"), "{}", prompts[1]);

    // What the search found is sent as the answer's sources.
    let cited: Vec<&Value> = events.iter().filter(|e| e["object"] == "chat.citations").collect();
    assert_eq!(cited.len(), 1, "{events:?}");
    let sources = cited[0]["citations"].as_array().unwrap();
    assert_eq!(sources.len(), 1);
    assert_eq!(sources[0]["document_name"], "Lease 2024.pdf");
    assert_eq!(sources[0]["source"], "document");
    assert_eq!(sources[0]["page_numbers"], json!([2]));
}

#[tokio::test]
#[serial]
async fn test_an_answer_that_never_searched_cites_nothing() {
    let (svc, _) = document_rounds(&["Hello! How can I help?"]);
    let events = run(plain_turn(), &svc).await;
    assert!(svc.framework_tool_calls.lock().is_empty());
    assert!(!events.iter().any(|e| e["object"] == "chat.citations"), "{events:?}");
}

#[tokio::test]
#[serial]
async fn test_a_model_that_calls_no_tools_is_told_it_cant_read_the_documents() {
    publish_models();
    let prompts: Arc<Mutex<Vec<String>>> = Arc::default();
    let seen = prompts.clone();
    let svc = Arc::new(FakeChatService::with_stream(move |prompt, _| {
        seen.lock().push(prompt.to_string());
        Box::new(vec![Ok(chunk("I can't read your documents with this model."))].into_iter())
    }));
    *svc.device.label.lock() = Some("ct-plain".to_string());
    *svc.device.native_tools.lock() = false;
    let names = vec!["Lease 2024.pdf".to_string()];
    *svc.framework_tools.lock() = document_tools::definitions(&names);
    run(plain_turn(), &svc).await;

    let svc_prompts = prompts.clone();
    let prompts = prompts.lock().clone();
    let answered = prompts.last().expect("the model was asked");
    assert!(!answered.starts_with("<slp_tools>"), "no tools for a model that calls none");
    assert!(answered.contains("this model can't read"), "{answered}");
    assert!(answered.contains("supports tools"), "{answered}");
    assert!(svc.framework_tool_calls.lock().is_empty());

    // With no documents in the project there is nothing to say.
    let asked = prompts.len();
    svc.framework_tools.lock().clear();
    run(plain_turn(), &svc).await;
    let later: Vec<String> = svc_prompts.lock().iter().skip(asked).cloned().collect();
    assert!(later.iter().all(|p| !p.contains("can't read")), "{later:?}");
}

#[test]
fn test_a_document_found_twice_is_one_source() {
    let mut cited = vec![document_citation("d1", "Lease 2024.pdf", json!([2]))];
    cited[0].insert("_chunks".to_string(), json!(["Notice is sixty days."]));
    cited[0].insert("_vectors".to_string(), json!([[1, 2]]));
    let mut again = document_citation("d1", "Lease 2024.pdf", json!([2, 7]));
    again.insert("_chunks".to_string(), json!(["Notice is sixty days.", "Rent is due on the first."]));
    again.insert("_vectors".to_string(), json!([[1, 2], [3, 4]]));
    merge_citations(&mut cited, vec![again, document_citation("d2", "notes.md", json!([]))]);

    assert_eq!(cited.len(), 2);
    assert_eq!(cited[0]["page_numbers"], json!([2, 7]));
    assert_eq!(cited[0]["_chunks"], json!(["Notice is sixty days.", "Rent is due on the first."]));
    assert_eq!(cited[0]["_vectors"], json!([[1, 2], [3, 4]]));
    assert_eq!(cited[1]["document_id"], "d2");
}

// ------------------------------------------------------------------ images

#[tokio::test]
#[serial]
async fn test_a_model_that_calls_tools_is_offered_the_image_tool() {
    let call = "<tool_call>{\"name\": \"image_create\", \"arguments\": {\"svg\": \"<svg></svg>\", \"title\": \"the login flow\"}}</tool_call>";
    let (svg, prompts) = rounds(&[call, "Here it is."]);
    svg.framework_tools.lock().extend(image_tools::definitions());
    let events = run(plain_turn(), &svg).await;

    assert_eq!(svg.framework_tool_calls.lock().len(), 1);
    assert_eq!(svg.framework_tool_calls.lock()[0].0, "image_create");
    assert!(tool_calls(&events).is_empty(), "the framework draws; the call is not the client's");
    let said = statuses(&events);
    assert!(said.iter().any(|m| m == "Drawing the login flow"), "{said:?}");
    let prompts = prompts.lock().clone();
    assert!(prompts[0].contains("IMAGES: You can make images."), "{}", prompts[0]);
    assert!(prompts[1].contains("result of image_create"), "{}", prompts[1]);
    assert_eq!(text(&events), "Here it is.");
}

/// A model that spends its rounds reading before it draws still gets to draw:
/// the lookups are over, the image is what was asked for.
#[tokio::test]
#[serial]
async fn test_a_model_that_read_first_can_still_draw() {
    let call = "<tool_call>{\"name\": \"image_create\", \"arguments\": {\"svg\": \"<svg></svg>\"}}</tool_call>";
    let (svc, prompts) = rounds(&[SEARCH_CALL, SEARCH_CALL, SEARCH_CALL, call, "Here it is."]);
    svc.framework_tools.lock().extend(image_tools::definitions());
    let events = run(plain_turn(), &svc).await;

    let ran: Vec<String> = svc.framework_tool_calls.lock().iter().map(|c| c.0.clone()).collect();
    assert_eq!(ran, ["web_search", "web_search", "web_search", "image_create"]);
    let prompts = prompts.lock().clone();
    let closing = &prompts[MAX_FRAMEWORK_TOOL_ROUNDS];
    let offered = closing.split("</slp_tools>").next().unwrap_or_default();
    assert!(offered.contains("image_create") && !offered.contains("web_search"), "{offered}");
    assert!(closing.contains("draw it now"), "{closing}");
    assert!(text(&events).ends_with("Here it is."));
}

/// One that only ever draws is stopped too.
#[tokio::test]
#[serial]
async fn test_a_model_that_keeps_drawing_is_made_to_answer() {
    let call = "<tool_call>{\"name\": \"image_create\", \"arguments\": {\"svg\": \"<svg></svg>\"}}</tool_call>";
    let (svc, prompts) = rounds(&[call]);
    svc.framework_tools.lock().extend(image_tools::definitions());
    let events = run(plain_turn(), &svc).await;

    assert_eq!(finish(&events).as_deref(), Some("stop"));
    assert_eq!(svc.framework_tool_calls.lock().len(), MAX_FRAMEWORK_TOOL_ROUNDS + DRAWING_ROUNDS);
    assert!(prompts.lock().last().unwrap().starts_with("<slp_tools>[]"), "nothing is offered at the end");
}

/// A model that writes the picture into its answer, as a small one does
/// however it is told to call the tool: the user gets the image, not the code.
#[tokio::test]
#[serial]
async fn test_a_picture_written_into_the_answer_is_shown_as_the_image() {
    let svg = "<svg viewBox=\"0 0 10 10\"><circle cx=\"5\" cy=\"5\" r=\"4\"/></svg>";
    let (svc, _) = service("ct-cloud", true, &format!("Here is the diagram.\n\n```svg\n{svg}\n```\n\nIt shows a circle."));
    *svc.framework_tools.lock() = image_tools::definitions();
    let events = run(plain_turn(), &svc).await;

    assert_eq!(text(&events), "Here is the diagram.\n\n![Image](drawn)\n\nIt shows a circle.");
    assert!(!deltas(&events).iter().any(|d| d["content"].as_str().is_some_and(|c| c.contains('`') || c.contains("<sv"))));
    assert_eq!(svc.session_writes.lock()[1].2, "Here is the diagram.\n\n![Image](drawn)\n\nIt shows a circle.");

    // Without the image tool on offer the answer is the model's, as written.
    let (svc, _) = service("ct-cloud", true, &format!("```svg\n{svg}\n```"));
    *svc.framework_tools.lock() = web_tools::definitions();
    assert_eq!(text(&run(plain_turn(), &svc).await), format!("```svg\n{svg}\n```"));
    assert!(svc.drawn.lock().is_empty());
}

/// A small model miscopies the address of the image it made: the answer shows
/// the image all the same, and is kept that way.
#[tokio::test]
#[serial]
async fn test_an_image_address_the_model_miscopied_is_put_right() {
    const IMAGE: &str = "4e1b6296-a49e-4a09-a863-01713fa4ddb0.svg";
    // As Qwen3.5 4B wrote it.
    const MISCOPIED: &str = "4e1b6296-a49e-4a09-a863-0171-0fa4ddb0.svg";
    let call = "<tool_call>{\"name\": \"image_create\", \"arguments\": {\"svg\": \"<svg></svg>\"}}</tool_call>";
    let shown = format!("![A pencil](http://127.0.0.1:1/v1/images/{IMAGE})");
    let dir = tempfile::tempdir().unwrap();
    let drawing = |answer: &str| {
        let (svc, _) = rounds(&[call, answer]);
        svc.framework_tools.lock().extend(image_tools::definitions());
        *svc.image_made.lock() = Some((dir.path().to_path_buf(), IMAGE.to_string()));
        svc
    };

    let svc = drawing(&format!("![Image](http://127.0.0.1:1/v1/images/{MISCOPIED})\n\nHere is a pencil."));
    let events = run(plain_turn(), &svc).await;
    let answer = format!("![Image](http://127.0.0.1:1/v1/images/{IMAGE})\n\nHere is a pencil.");
    assert_eq!(text(&events), answer);
    assert_eq!(svc.session_writes.lock()[1].2, answer);

    // Copied right, it is left as written.
    let svc = drawing(&format!("{shown}\n\nHere is a pencil."));
    assert_eq!(text(&run(plain_turn(), &svc).await), format!("{shown}\n\nHere is a pencil."));

    // Left out of the answer, it is shown after it.
    let svc = drawing("Here is a pencil.");
    let events = run(plain_turn(), &svc).await;
    assert_eq!(text(&events), format!("Here is a pencil.\n\n{shown}"));
    assert_eq!(svc.session_writes.lock()[1].2, format!("Here is a pencil.\n\n{shown}"));
    assert_eq!(finish(&events).as_deref(), Some("stop"));
}

fn save_issue_tool() -> Value {
    json!({"type": "function", "function": {"name": "save_issue", "description": "save_issue in Linear",
        "parameters": {"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"]}}})
}

/// The user's connections are the answering model's to call, beside the
/// framework's tools: nothing is planned over them ahead of it.
#[tokio::test]
#[serial]
async fn test_a_model_that_calls_tools_is_offered_the_connections_tools() {
    let (svc, prompts) = rounds(&[
        "<tool_call>{\"name\": \"save_issue\", \"arguments\": {\"title\": \"Slow page\"}}</tool_call>",
        "Filed ENG-7.",
    ]);
    *svc.connection_tools.lock() = vec![save_issue_tool()];
    let events = run(plain_turn(), &svc).await;

    assert_eq!(text(&events), "Filed ENG-7.");
    assert!(tool_calls(&events).is_empty(), "the call is run here, not sent to the client");
    assert_eq!(
        svc.framework_tool_calls.lock().clone(),
        vec![("save_issue".to_string(), "{\"title\":\"Slow page\"}".to_string())]
    );
    assert_eq!(svc.orchestrate_connections.lock().clone(), vec![true], "the planner leaves them alone");
    let prompts = prompts.lock().clone();
    assert!(prompts[0].contains("save_issue") && prompts[0].contains("web_search"), "{}", prompts[0]);
    assert!(prompts[0].contains("CONNECTIONS: You have tools from the apps the user has connected."), "{}", prompts[0]);
    assert!(prompts[1].contains("result of save_issue"), "{}", prompts[1]);
    assert!(statuses(&events).iter().any(|m| m == "Calling save_issue"), "{:?}", statuses(&events));
}

/// A model that calls no tools has its connections planned over and called
/// for it, as before.
#[tokio::test]
#[serial]
async fn test_a_model_that_calls_no_tools_leaves_its_connections_to_the_planner() {
    let (svc, prompts) = service("ct-small", false, "unused");
    *svc.connection_tools.lock() = vec![save_issue_tool()];
    let events = run(plain_turn(), &svc).await;

    assert_eq!(text(&events), "plain");
    assert_eq!(svc.orchestrate_connections.lock().clone(), vec![false]);
    assert!(prompts.lock().is_empty(), "no tools turn");
}

/// Work in a connection takes more rounds than a lookup is given.
#[tokio::test]
#[serial]
async fn test_a_turn_with_connections_gets_more_rounds() {
    let call = "<tool_call>{\"name\": \"save_issue\", \"arguments\": {\"title\": \"x\"}}</tool_call>";
    let (svc, _) = rounds(&[call, call, call, call, "Done."]);
    *svc.connection_tools.lock() = vec![save_issue_tool()];
    let events = run(plain_turn(), &svc).await;

    assert_eq!(text(&events), "Done.");
    assert_eq!(svc.framework_tool_calls.lock().len(), 4);
}

// ------------------------------------------------------------------ memory

/// The one model the user chose doesn't fit: they are told so, and nothing
/// else answers in its place.
#[tokio::test]
#[serial]
async fn test_a_selected_model_that_cannot_run_ends_the_turn_with_why() {
    let (svc, prompts) = rounds(&["never written"]);
    *svc.device.unavailable.lock() = Some("**big doesn't fit in this computer's memory**".to_string());
    let events = run(plain_turn(), &svc).await;

    assert_eq!(text(&events), "**big doesn't fit in this computer's memory**");
    assert_eq!(finish(&events).as_deref(), Some("stop"));
    assert!(prompts.lock().is_empty(), "no model is asked anything");
}

// ------------------------------------------------------------------ the tier

/// A turn the planner sent to the answer tier is answered there with nothing
/// gathered for it: a selected model answers "draw a cat" itself, and is the
/// one the tools were checked against.
#[test]
fn test_a_turn_routed_to_the_answer_tier_is_answered_there_without_context() {
    use smartloop::api::routers::chat::routed_response_tier;
    use smartloop::types::ANSWER_TIER;
    assert_eq!(routed_response_tier(&None, false, Some(ANSWER_TIER)), Some(ANSWER_TIER));
    assert_eq!(routed_response_tier(&None, false, None), None);
    assert_eq!(routed_response_tier(&Some("found".to_string()), false, None), Some(ANSWER_TIER));
}

// ------------------------------------------------------------ usage frame

/// What each fake model call reports using.
fn call_usage() -> LlmUsage {
    LlmUsage {
        model: "ct-cloud".into(),
        prompt_tokens: 100,
        completion_tokens: 20,
        cache_read_tokens: 60,
        cache_creation_tokens: 5,
    }
}

/// [`rounds`], with every model call ending on [`call_usage`].
fn rounds_with_usage(replies: &[&str]) -> Arc<FakeChatService> {
    publish_models();
    let calls: Arc<Mutex<usize>> = Arc::default();
    let replies: Vec<String> = replies.iter().map(|r| r.to_string()).collect();
    let svc = Arc::new(FakeChatService::with_stream(move |_prompt, _| {
        let mut calls = calls.lock();
        let reply = replies[(*calls).min(replies.len() - 1)].clone();
        *calls += 1;
        let last = GenerationChunk { text: String::new(), usage: Some(call_usage()) };
        Box::new(vec![Ok(chunk(&reply)), Ok(last)].into_iter())
    }));
    *svc.device.label.lock() = Some("ct-cloud".to_string());
    *svc.device.native_tools.lock() = true;
    *svc.framework_tools.lock() = web_tools::definitions();
    svc
}

/// The turn's `chat.usage` frames, and where the first sits among `events`.
fn usage_frames(events: &[Value]) -> Vec<(usize, &Value)> {
    events.iter().enumerate().filter(|(_, e)| e["object"] == "chat.usage").collect()
}

/// Where the finishing chunk sits among `events`.
fn finish_at(events: &[Value]) -> usize {
    events.iter().position(|e| e.pointer("/choices/0/finish_reason").is_some_and(Value::is_string)).unwrap()
}

#[tokio::test]
#[serial]
async fn test_a_turn_ending_in_client_calls_reports_its_usage_first() {
    let svc = rounds_with_usage(&[
        "Let me look.\n<tool_call>{\"name\": \"bash\", \"arguments\": {\"command\": \"ls\"}}</tool_call>",
    ]);
    let events = run(first_turn(), &svc).await;

    assert_eq!(finish(&events).as_deref(), Some("tool_calls"));
    let frames = usage_frames(&events);
    assert_eq!(frames.len(), 1);
    let (at, frame) = frames[0];
    assert!(at < finish_at(&events), "sent before the finish a client stops reading at");
    assert_eq!(frame["model"], "ct-cloud");
    assert_eq!(frame["prompt_tokens"], 100);
    assert_eq!(frame["completion_tokens"], 20);
    assert_eq!(frame["total_tokens"], 120);
    assert_eq!(frame["cache_read_tokens"], 60);
    assert_eq!(frame["cache_creation_tokens"], 5);
    assert_eq!(frame["max_context_tokens"], 4096);
}

#[tokio::test]
#[serial]
async fn test_a_turn_sums_usage_over_the_frameworks_rounds() {
    let svc = rounds_with_usage(&[SEARCH_CALL, "The 2024 edition is stable."]);
    let events = run(first_turn(), &svc).await;

    assert_eq!(finish(&events).as_deref(), Some("stop"));
    let frames = usage_frames(&events);
    assert_eq!(frames.len(), 1, "one frame for the turn");
    let (at, frame) = frames[0];
    assert!(at < finish_at(&events));
    assert_eq!(frame["prompt_tokens"], 200, "both model calls counted");
    assert_eq!(frame["completion_tokens"], 40);
    assert_eq!(frame["cache_read_tokens"], 120);
}

#[tokio::test]
#[serial]
async fn test_a_turn_that_fails_still_reports_what_it_used() {
    publish_models();
    let calls: Arc<Mutex<usize>> = Arc::default();
    let svc = Arc::new(FakeChatService::with_stream(move |_prompt, _| {
        let mut calls = calls.lock();
        *calls += 1;
        if *calls > 1 {
            return Box::new(vec![Err(anyhow::anyhow!("The model stopped answering."))].into_iter());
        }
        let last = GenerationChunk { text: String::new(), usage: Some(call_usage()) };
        Box::new(vec![Ok(chunk(SEARCH_CALL)), Ok(last)].into_iter())
    }));
    *svc.device.label.lock() = Some("ct-cloud".to_string());
    *svc.device.native_tools.lock() = true;
    *svc.framework_tools.lock() = web_tools::definitions();

    let events = run(first_turn(), &svc).await;

    assert!(statuses(&events).iter().any(|m| m.contains("stopped answering")));
    let frames = usage_frames(&events);
    assert_eq!(frames.len(), 1, "the round that ran is reported");
    let (at, frame) = frames[0];
    assert!(at < finish_at(&events));
    assert_eq!(frame["prompt_tokens"], 100);
    assert_eq!(frame["completion_tokens"], 20);
}

#[tokio::test]
#[serial]
async fn test_a_turn_whose_model_reports_no_usage_is_counted() {
    let (svc, _) = service("ct-large", true, "There are two entries.");
    let events = run(second_round(), &svc).await;

    let frames = usage_frames(&events);
    assert_eq!(frames.len(), 1);
    let frame = frames[0].1;
    assert_eq!(frame["prompt_tokens"], 10, "the service's own count");
    assert_eq!(frame["completion_tokens"], 10);
    assert_eq!(frame["cache_read_tokens"], 0);
    assert!(frame["model"].as_str().is_some_and(|m| !m.is_empty()));
}
