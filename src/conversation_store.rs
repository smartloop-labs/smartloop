//! Persistent JSONL conversation store.
//!
//! Port of `smartloop/conversation_store.py`.  Each session is stored as
//! `<home_dir>/conversations/<session_id>.jsonl` where every line is a
//! JSON-encoded `{"role": ..., "content": ...}` message.  Serialization and
//! deserialization are intentionally trivial so the file can be inspected or
//! replayed with any JSON tool.
//!
//! A client may keep a session somewhere of its own instead, such as a
//! project's `.docent/conversations/`, so the people sharing the project
//! share its conversations too: see [`ConversationStore::place`].  The
//! session then lives there alone, never in both places.

use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use parking_lot::RwLock;

use serde::{Deserialize, Serialize};

/// One chat message as persisted (and as accepted by the chat API).
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct MessageInput {
    pub role: String,
    pub content: String,
    #[serde(default)]
    pub message_id: Option<String>,
    #[serde(default)]
    pub rating: Option<String>,
    #[serde(default)]
    pub citations: Option<Vec<serde_json::Value>>,
}

impl MessageInput {
    /// A message with only `role` and `content` set.
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        MessageInput { role: role.into(), content: content.into(), ..Default::default() }
    }
}

/// Persist chat sessions as JSONL files under `<home_dir>/conversations/`.
#[derive(Debug, Clone)]
pub struct ConversationStore {
    dir: PathBuf,
    /// Sessions a client keeps in a folder of its own, by session id.
    placed: Arc<RwLock<HashMap<String, PathBuf>>>,
}

impl ConversationStore {
    /// Create the store, making `<home_dir>/conversations/` if needed.
    pub fn new(home_dir: &str) -> std::io::Result<Self> {
        let dir = PathBuf::from(home_dir).join("conversations");
        fs::create_dir_all(&dir)?;
        Ok(ConversationStore { dir, placed: Arc::default() })
    }

    fn path(&self, session_id: &str) -> PathBuf {
        let file = format!("{session_id}.jsonl");
        match self.placed.read().get(session_id) {
            Some(dir) => dir.join(file),
            None => self.dir.join(file),
        }
    }

    /// Keep `session_id` in `dir` from now on rather than in the home's
    /// `conversations/`.  A session already kept in the home moves there, so
    /// it is never in both; one already in `dir` stays as it is.
    ///
    /// `dir` must be absolute, and the session id a plain file name.
    pub fn place(&self, session_id: &str, dir: &Path) -> std::io::Result<()> {
        let invalid = |what: String| std::io::Error::new(std::io::ErrorKind::InvalidInput, what);
        if !dir.is_absolute() {
            return Err(invalid(format!("conversation folder is not absolute: {}", dir.display())));
        }
        if !is_file_name(session_id) {
            return Err(invalid(format!("session id is not a file name: {session_id}")));
        }
        if self.placed.read().get(session_id).is_some_and(|d| d == dir) {
            return Ok(());
        }
        fs::create_dir_all(dir)?;
        let from = self.path(session_id);
        let to = dir.join(format!("{session_id}.jsonl"));
        if from != to && from.exists() && !to.exists() {
            // A rename fails across file systems: copy it over, then remove it.
            if fs::rename(&from, &to).is_err() {
                fs::copy(&from, &to)?;
                fs::remove_file(&from)?;
            }
        }
        self.placed.write().insert(session_id.to_string(), dir.to_path_buf());
        Ok(())
    }

    /// Return all messages for `session_id`; empty when no file exists.
    ///
    /// Lines that are not valid JSON are skipped; JSON that does not validate
    /// as a message is an error, as pydantic's validation error was.
    pub fn load(&self, session_id: &str) -> std::io::Result<Vec<MessageInput>> {
        let path = self.path(session_id);
        if !path.exists() {
            return Ok(Vec::new());
        }
        let mut messages = Vec::new();
        for line in BufReader::new(fs::File::open(&path)?).lines() {
            let line = line?;
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let Ok(value) = serde_json::from_str::<serde_json::Value>(line) else {
                continue;
            };
            let message = serde_json::from_value::<MessageInput>(value)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
            messages.push(message);
        }
        Ok(messages)
    }

    /// Append a single message to `session_id`'s JSONL file.
    pub fn append(&self, session_id: &str, message: &MessageInput) -> std::io::Result<()> {
        let mut fh = OpenOptions::new().create(true).append(true).open(self.path(session_id))?;
        fh.write_all(format!("{}\n", to_json(message)?).as_bytes())
    }

    /// Rewrite the entire session file with `messages`.
    pub fn save(&self, session_id: &str, messages: &[MessageInput]) -> std::io::Result<()> {
        let mut out = String::new();
        for msg in messages {
            out.push_str(&to_json(msg)?);
            out.push('\n');
        }
        fs::write(self.path(session_id), out)
    }

    /// True when a conversation file exists for `session_id`.
    pub fn exists(&self, session_id: &str) -> bool {
        self.path(session_id).exists()
    }
}

/// Whether `name` names a file in a folder, and nothing beyond it.
fn is_file_name(name: &str) -> bool {
    !name.is_empty() && !name.starts_with('.') && name.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
}

/// `model_dump_json()`: compact JSON with `None` fields as `null`.
fn to_json(message: &MessageInput) -> std::io::Result<String> {
    serde_json::to_string(message).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store() -> (tempfile::TempDir, ConversationStore) {
        let home = tempfile::tempdir().unwrap();
        let store = ConversationStore::new(home.path().to_str().unwrap()).unwrap();
        (home, store)
    }

    #[test]
    fn a_placed_session_is_kept_in_its_folder() {
        let (home, store) = store();
        let project = tempfile::tempdir().unwrap();
        let dir = project.path().join(".docent/conversations");
        store.place("s1", &dir).unwrap();
        store.append("s1", &MessageInput::new("user", "hi")).unwrap();
        assert!(dir.join("s1.jsonl").exists());
        assert!(!home.path().join("conversations/s1.jsonl").exists());
        assert_eq!(store.load("s1").unwrap(), vec![MessageInput::new("user", "hi")]);
        // Others stay in the home.
        store.append("s2", &MessageInput::new("user", "yo")).unwrap();
        assert!(home.path().join("conversations/s2.jsonl").exists());
    }

    #[test]
    fn placing_a_session_moves_it_out_of_the_home() {
        let (home, store) = store();
        store.append("s1", &MessageInput::new("user", "before")).unwrap();
        let project = tempfile::tempdir().unwrap();
        store.place("s1", project.path()).unwrap();
        store.append("s1", &MessageInput::new("assistant", "after")).unwrap();
        assert!(!home.path().join("conversations/s1.jsonl").exists());
        let messages = store.load("s1").unwrap();
        assert_eq!(messages.iter().map(|m| m.content.as_str()).collect::<Vec<_>>(), ["before", "after"]);
    }

    #[test]
    fn a_session_already_in_its_folder_is_left_as_it_is() {
        let (home, store) = store();
        let project = tempfile::tempdir().unwrap();
        fs::write(project.path().join("s1.jsonl"), "{\"role\":\"user\",\"content\":\"theirs\"}\n").unwrap();
        fs::write(home.path().join("conversations/s1.jsonl"), "{\"role\":\"user\",\"content\":\"mine\"}\n").unwrap();
        store.place("s1", project.path()).unwrap();
        assert_eq!(store.load("s1").unwrap()[0].content, "theirs");
    }

    #[test]
    fn a_relative_folder_or_a_path_for_an_id_is_refused() {
        let (_home, store) = store();
        assert!(store.place("s1", Path::new("rel/dir")).is_err());
        let project = tempfile::tempdir().unwrap();
        assert!(store.place("../s1", project.path()).is_err());
        assert!(store.place("a/b", project.path()).is_err());
    }
}
