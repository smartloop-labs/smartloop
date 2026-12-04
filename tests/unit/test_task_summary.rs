//! Task summary: a client running a task over several turns sends the record
//! it keeps with each turn, and the model calls `summarize` with
//! `{"source": "task"}` to have the answer model turn it into a few lines,
//! which go to the client as a `chat.summary` event.  The record is capped
//! before the model reads it.

use smartloop::agents::context_tools::{
    task_record, MAX_COMMANDS, OUTPUT_MAX_CHARS, REPLY_MAX_CHARS, SUMMARIZE,
};
use smartloop::api::model::{TaskCheck, TaskCommand, TaskFile, TaskSummaryRequest};
use smartloop::api::routers::chat::{run_context_tool, ContextToolTurn};

use crate::shared::api_chat::FakeChatService;

fn finished_task() -> TaskSummaryRequest {
    TaskSummaryRequest {
        request: "add a --verbose flag".to_string(),
        reply: "Done.".to_string(),
        files: vec![TaskFile { path: "src/main.rs".to_string(), change: "updated".to_string(), added: 12, removed: 3 }],
        commands: vec![TaskCommand { command: "cargo build".to_string(), exit_code: Some(0), output: "Finished".to_string() }],
        checks: vec![TaskCheck { command: "cargo test".to_string(), passed: true }],
        ..TaskSummaryRequest::default()
    }
}

/// The request as docent sends it: docent's tests hold the same file and
/// check its request body against it, so a field renamed on either side
/// fails a test rather than every summary.  Fields here default when
/// missing, so the request is read back out too: a field this side doesn't
/// know would otherwise be dropped without a word.
const CONTRACT: &str = include_str!("../fixtures/task-summary-request.json");

#[test]
fn test_the_request_keeps_to_the_docent_contract() {
    let request: TaskSummaryRequest = serde_json::from_str(CONTRACT).expect("the contract parses");
    assert_eq!(
        request,
        TaskSummaryRequest {
            project_id: Some("p1".to_string()),
            request: "add a --verbose flag".to_string(),
            reply: "Done.".to_string(),
            files: vec![
                TaskFile { path: "src/main.rs".to_string(), change: "updated".to_string(), added: 12, removed: 3 },
                TaskFile { path: "src/cli.rs".to_string(), change: "created".to_string(), added: 40, removed: 0 },
            ],
            commands: vec![
                TaskCommand { command: "cargo build".to_string(), exit_code: Some(0), output: "Finished".to_string() },
                TaskCommand { command: "cargo run".to_string(), exit_code: None, output: String::new() },
            ],
            checks: vec![TaskCheck { command: "cargo test".to_string(), passed: true }],
        }
    );
    let contract: serde_json::Value = serde_json::from_str(CONTRACT).unwrap();
    assert_eq!(serde_json::to_value(&request).unwrap(), contract, "every field docent sends is read");
}

#[test]
fn test_the_record_lists_what_the_task_did() {
    let record = task_record(&finished_task());
    assert!(record.starts_with("Task: add a --verbose flag\n"), "{record}");
    assert!(record.contains("- updated src/main.rs (+12 -3)"), "{record}");
    assert!(record.contains("- `cargo build` -> exit 0\n    Finished"), "{record}");
    assert!(record.contains("- `cargo test`: passed"), "{record}");
    assert!(record.contains("Last reply:\nDone."), "{record}");
}

#[test]
fn test_a_task_that_did_nothing_has_no_record() {
    let request = TaskSummaryRequest { request: "hi".to_string(), ..TaskSummaryRequest::default() };
    assert_eq!(task_record(&request), "");
}

#[test]
fn test_long_parts_are_capped() {
    let mut request = finished_task();
    request.reply = "r".repeat(REPLY_MAX_CHARS + 500);
    request.commands = (0..MAX_COMMANDS + 5)
        .map(|i| TaskCommand { command: format!("step {i}"), exit_code: Some(0), output: format!("{}END", "o".repeat(OUTPUT_MAX_CHARS)) })
        .collect();
    let record = task_record(&request);
    assert!(record.contains("(5 earlier commands omitted)"), "{record}");
    assert!(!record.contains("`step 4`"), "the oldest commands are dropped");
    assert!(record.contains(&format!("`step {}`", MAX_COMMANDS + 4)), "the latest command is kept");
    assert!(record.contains("END"), "an output keeps its end");
    assert!(!record.contains(&"o".repeat(OUTPUT_MAX_CHARS)), "an output is cut to its tail");
    assert!(!record.contains(&"r".repeat(REPLY_MAX_CHARS + 1)), "the reply is cut");
}

fn turn(task: Option<TaskSummaryRequest>, said: &str) -> ContextToolTurn {
    ContextToolTurn {
        images: Vec::new(),
        user_message: "add a --verbose flag".to_string(),
        history: None,
        task,
        said: said.to_string(),
    }
}

#[test]
fn test_the_model_summary_goes_to_the_client_and_the_model() {
    let svc = FakeChatService::default();
    *svc.task_summary.lock() = Some("  Added a --verbose flag to src/main.rs; tests pass.\n".to_string());
    let (result, summary) = run_context_tool(&svc, SUMMARIZE, r#"{"source": "task"}"#, turn(Some(finished_task()), ""));
    assert_eq!(summary.as_deref(), Some("Added a --verbose flag to src/main.rs; tests pass."));
    assert!(result.contains("Shown to the user") && result.contains("Don't repeat it"), "{result}");
    assert_eq!(svc.task_records.lock().as_slice(), [task_record(&finished_task())]);
}

#[test]
fn test_the_reply_so_far_is_the_tasks_last() {
    let svc = FakeChatService::default();
    *svc.task_summary.lock() = Some("ok".to_string());
    run_context_tool(&svc, SUMMARIZE, r#"{"source": "task"}"#, turn(Some(finished_task()), "Wrote src/cli.rs"));
    let records = svc.task_records.lock();
    assert!(records[0].contains("Last reply:\nWrote src/cli.rs"), "{}", records[0]);
}

#[test]
fn test_no_summary_goes_nowhere() {
    let svc = FakeChatService::default();
    let (result, summary) = run_context_tool(&svc, SUMMARIZE, r#"{"source": "task"}"#, turn(Some(finished_task()), ""));
    assert_eq!(summary, None);
    assert!(result.starts_with("No summary"), "{result}");

    *svc.task_summary.lock() = Some("   ".to_string());
    let (_, summary) = run_context_tool(&svc, SUMMARIZE, r#"{"source": "task"}"#, turn(Some(finished_task()), ""));
    assert_eq!(summary, None, "a blank summary is no summary");
}

#[test]
fn test_a_turn_without_a_task_says_so() {
    let svc = FakeChatService::default();
    let (result, summary) = run_context_tool(&svc, SUMMARIZE, r#"{"source": "task"}"#, turn(None, ""));
    assert_eq!(summary, None);
    assert!(result.contains("no task"), "{result}");
    assert!(svc.task_records.lock().is_empty());
}
