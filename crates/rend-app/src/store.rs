//! Everything the app remembers between runs, stored as JSON in the user's
//! config folder (or `REND_STATE_FILE`). Nothing here leaves the computer.

use rend_core::paths;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const MAX_SESSIONS: usize = 8;
pub const MAX_HISTORY: usize = 20;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThemeChoice {
    #[default]
    System,
    Dark,
    Light,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineChoice {
    /// Rend's own experimental decoder, inside the app.
    #[default]
    Rend,
    /// A llama.cpp executable whose memory Rend measures, and can limit on
    /// Windows through a Job Object (`engine_limit_mib`).
    External,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    User,
    RendEngine,
    External,
    /// A role a newer version wrote; shown as an engine turn, not dropped.
    #[default]
    #[serde(other)]
    Unknown,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Turn {
    pub role: Role,
    pub text: String,
    pub meta: String,
    pub failed: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Session {
    pub id: u64,
    pub title: String,
    pub updated: u64,
    pub turns: Vec<Turn>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Fit,
    DidNotFit,
    /// Also the catch-all for outcomes a newer version wrote: anything
    /// this build doesn't recognize is shown as a failed run.
    #[default]
    #[serde(other)]
    Failed,
}

/// The installed external engine's attempt under the same memory limit.
/// `None` when no external engine is set up or the platform cannot enforce
/// the cap. `completed` is false when the kernel cap stopped it — that is
/// the honest comparison, not a bug.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ExternalCapRun {
    pub engine: String,
    pub completed: bool,
    /// Kernel-measured whole-process peak commit, when the run happened
    /// inside a Job Object.
    pub process_peak: Option<u64>,
    pub seconds: f64,
    /// Short reason line — e.g. the engine's own allocation error.
    pub detail: String,
}

/// One live Proof run, kept for history and for the saved report.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ProofRecord {
    pub when: u64,
    pub limit_mib: u32,
    pub outcome: Outcome,
    /// True when the operating system enforced the limit (Windows Job Object).
    pub enforced: bool,
    /// Whole-process peak reported by the operating system, when enforced.
    pub process_peak: Option<u64>,
    /// Peak of Rend's own budget tracker.
    pub owner_peak: Option<u64>,
    pub weights: u64,
    pub kv: u64,
    pub activations: u64,
    pub tokens: u32,
    pub seconds: f64,
    pub answer: String,
    pub model_name: String,
    pub model_bytes: u64,
    pub model_sha256: String,
    pub machine: String,
    pub detail: String,
    /// The external engine under the identical limit, for comparison.
    pub external: Option<ExternalCapRun>,
}

impl ProofRecord {
    /// The peak the result is judged by: the operating system's figure when it
    /// enforced the limit, otherwise Rend's own count.
    pub fn peak(&self) -> Option<u64> {
        if self.enforced {
            self.process_peak.or(self.owner_peak)
        } else {
            self.owner_peak
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Saved {
    pub theme: ThemeChoice,
    pub model: String,
    pub models_dir: String,
    pub reports_dir: String,
    pub engine: EngineChoice,
    /// True only when the user picked an engine themselves. An engine
    /// install may switch an untouched default to llama.cpp for speed;
    /// an explicit choice is never overridden.
    pub engine_user_set: bool,
    pub external_engine: String,
    pub answer_tokens: u32,
    pub temperature: f32,
    /// External engine profile: `laptop-8g` (true) or `double-capacity`.
    pub less_memory: bool,
    /// llama.cpp context window in tokens. 0 picks the profile default at
    /// send time (2,048 under `less_memory`, 4,096 otherwise); a saved value
    /// overrides that default.
    pub chat_ctx: u32,
    /// llama.cpp memory cap in MiB, enforced by a Windows Job Object.
    /// 0 — the default and old files' value — only measures the peak.
    pub engine_limit_mib: u32,
    pub chat_limit_mib: u32,
    pub proof_limit_mib: u32,
    pub panel_open: bool,
    pub sessions: Vec<Session>,
    pub active: usize,
    pub next_id: u64,
    pub first_answer_done: bool,
    pub proof_done: bool,
    pub history: Vec<ProofRecord>,
    pub genperf_program: String,
    pub genperf_file: String,
    pub genperf_prefetch: bool,
    /// Launch the chosen app one step above normal CPU priority. Windows
    /// only; absent in old state files, where it stays off.
    pub genperf_priority: bool,
    pub watch_dir: String,
}

impl Default for Saved {
    fn default() -> Self {
        Self {
            theme: ThemeChoice::System,
            model: String::new(),
            models_dir: paths::models_dir().display().to_string(),
            reports_dir: default_reports_dir(),
            engine: EngineChoice::Rend,
            engine_user_set: false,
            external_engine: String::new(),
            answer_tokens: 128,
            temperature: 0.7,
            less_memory: true,
            chat_ctx: 0,
            engine_limit_mib: 0,
            chat_limit_mib: 128,
            proof_limit_mib: 16,
            panel_open: true,
            sessions: Vec::new(),
            active: 0,
            next_id: 1,
            first_answer_done: false,
            proof_done: false,
            history: Vec::new(),
            genperf_program: String::new(),
            genperf_file: String::new(),
            genperf_prefetch: cfg!(any(target_os = "linux", windows)),
            genperf_priority: false,
            watch_dir: String::new(),
        }
    }
}

impl Saved {
    /// Where the state file lives: `REND_STATE_FILE`, or the config folder.
    pub fn file() -> PathBuf {
        std::env::var_os("REND_STATE_FILE")
            .map(PathBuf::from)
            .unwrap_or_else(|| paths::config_dir().join("desktop-state.json"))
    }

    /// Reads saved state, falling back to defaults when the file is missing
    /// or unreadable, so a damaged file never stops the app from starting.
    pub fn load(path: &Path) -> Self {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|text| serde_json::from_str(&text).ok())
            .unwrap_or_default()
    }

    /// Writes atomically: a temporary file, then a rename.
    pub fn store(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let temporary = path.with_extension("json.tmp");
        std::fs::write(&temporary, serde_json::to_vec_pretty(self)?)?;
        std::fs::rename(temporary, path)
    }

    fn take_id(&mut self) -> u64 {
        let id = self.next_id.max(1);
        self.next_id = id + 1;
        id
    }

    /// Adds an empty chat, removing the oldest beyond the limit of eight.
    /// An empty chat that is already open is reused.
    pub fn new_session(&mut self, now: u64) {
        if self
            .sessions
            .get(self.active)
            .is_some_and(|s| s.turns.is_empty())
        {
            return;
        }
        let id = self.take_id();
        self.sessions.push(Session {
            id,
            updated: now,
            ..Default::default()
        });
        while self.sessions.len() > MAX_SESSIONS {
            self.sessions.remove(0);
        }
        self.active = self.sessions.len() - 1;
    }

    pub fn active_session(&mut self, now: u64) -> &mut Session {
        if self.sessions.is_empty() {
            let id = self.take_id();
            self.sessions.push(Session {
                id,
                updated: now,
                ..Default::default()
            });
        }
        self.active = self.active.min(self.sessions.len() - 1);
        &mut self.sessions[self.active]
    }

    pub fn index_of(&self, id: u64) -> Option<usize> {
        self.sessions.iter().position(|s| s.id == id)
    }

    pub fn delete_session(&mut self, index: usize) {
        if index < self.sessions.len() {
            self.sessions.remove(index);
        }
        if self.active >= self.sessions.len() {
            self.active = self.sessions.len().saturating_sub(1);
        }
    }

    pub fn record_proof(&mut self, record: ProofRecord) {
        self.history.push(record);
        if self.history.len() > MAX_HISTORY {
            let extra = self.history.len() - MAX_HISTORY;
            self.history.drain(..extra);
        }
    }

    /// Gives ids to chats saved before ids existed.
    pub fn repair(&mut self) {
        for index in 0..self.sessions.len() {
            if self.sessions[index].id == 0 {
                let id = self.take_id();
                self.sessions[index].id = id;
            }
        }
        if self.active >= self.sessions.len() {
            self.active = self.sessions.len().saturating_sub(1);
        }
    }
}

fn default_reports_dir() -> String {
    crate::system::documents_dir()
        .map(|documents| documents.join("Rend"))
        .unwrap_or_else(|| paths::data_dir().join("reports"))
        .display()
        .to_string()
}

pub fn session_title(text: &str) -> String {
    let line = text.lines().next().unwrap_or("").trim();
    let mut title: String = line.chars().take(48).collect();
    if line.chars().count() > 48 {
        title.push('…');
    }
    title
}

#[cfg(test)]
mod tests {
    use super::*;

    fn user(text: &str) -> Turn {
        Turn {
            role: Role::User,
            text: text.into(),
            meta: String::new(),
            failed: false,
        }
    }

    #[test]
    fn keeps_at_most_eight_chats_and_reuses_an_empty_one() {
        let mut saved = Saved::default();
        for i in 0..12 {
            saved.new_session(i);
            saved
                .active_session(i)
                .turns
                .push(user(&format!("question {i}")));
        }
        assert_eq!(saved.sessions.len(), MAX_SESSIONS);
        assert_eq!(saved.active, MAX_SESSIONS - 1);
        assert_eq!(saved.sessions[0].turns[0].text, "question 4");
        saved.new_session(99);
        saved.new_session(100);
        assert_eq!(saved.sessions.len(), MAX_SESSIONS);
        assert!(saved.sessions.last().unwrap().turns.is_empty());
    }

    #[test]
    fn chat_ids_are_unique_and_survive_deletes() {
        let mut saved = Saved::default();
        saved.active_session(1).turns.push(user("a"));
        saved.new_session(2);
        saved.active_session(2).turns.push(user("b"));
        let ids: Vec<u64> = saved.sessions.iter().map(|s| s.id).collect();
        assert_eq!(ids, vec![1, 2]);
        saved.delete_session(0);
        assert_eq!(saved.index_of(2), Some(0));
        assert_eq!(saved.index_of(1), None);
    }

    #[test]
    fn deleting_the_last_chat_keeps_the_index_valid() {
        let mut saved = Saved::default();
        saved.active_session(1);
        saved.delete_session(0);
        assert!(saved.sessions.is_empty());
        assert_eq!(saved.active, 0);
        saved.active_session(2).title = "again".into();
        assert_eq!(saved.sessions.len(), 1);
    }

    #[test]
    fn titles_are_one_short_line() {
        assert_eq!(
            session_title("What is 17 × 23?\nthanks"),
            "What is 17 × 23?"
        );
        assert_eq!(
            session_title(&"x".repeat(60)),
            format!("{}…", "x".repeat(48))
        );
    }

    #[test]
    fn state_round_trips_through_a_file_and_tolerates_damage() {
        let path = std::env::temp_dir().join(format!("rend-state-{}.json", std::process::id()));
        let mut saved = Saved {
            model: "a.gguf".into(),
            ..Saved::default()
        };
        saved.active_session(1).turns.push(user("hi"));
        saved.store(&path).unwrap();
        let back = Saved::load(&path);
        assert_eq!(back.model, "a.gguf");
        assert_eq!(back.sessions[0].turns[0].text, "hi");
        std::fs::write(&path, b"{ not json").unwrap();
        assert_eq!(Saved::load(&path).answer_tokens, 128);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn old_records_with_missing_fields_do_not_wipe_the_file() {
        // Before defaults on the nested records, one history entry lacking
        // `weights`/`answer` — or one turn with an unrecognized role —
        // failed the whole parse and reset every setting and chat.
        let path = std::env::temp_dir().join(format!("rend-state-old-{}.json", std::process::id()));
        std::fs::write(
            &path,
            r#"{"model":"kept.gguf","sessions":[{"id":7,"title":"old","updated":5,"turns":[{"role":"sidekick","text":"hello"}]}],"history":[{"when":9,"limit_mib":16,"outcome":"fit"},{"when":10,"limit_mib":8,"outcome":"greener"}]}"#,
        )
        .unwrap();
        let saved = Saved::load(&path);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(saved.model, "kept.gguf");
        assert_eq!(saved.sessions[0].turns[0].text, "hello");
        assert_eq!(saved.sessions[0].turns[0].role, Role::Unknown);
        assert_eq!(saved.history[0].outcome, Outcome::Fit);
        assert_eq!(saved.history[0].answer, "");
        assert_eq!(saved.history[1].outcome, Outcome::Failed);
    }

    #[test]
    fn old_files_without_ids_are_repaired() {
        let mut saved: Saved =
            serde_json::from_str(r#"{"sessions":[{"title":"x","updated":1,"turns":[]}]}"#).unwrap();
        saved.repair();
        assert_eq!(saved.sessions[0].id, 1);
        assert_eq!(saved.next_id, 2);
    }

    #[test]
    fn old_files_without_chat_ctx_keep_the_automatic_default() {
        let saved: Saved = serde_json::from_str(r#"{"less_memory":false}"#).unwrap();
        // 0 means "pick the profile default", so old files follow less_memory.
        assert_eq!(saved.chat_ctx, 0);
        assert!(!saved.less_memory);
    }

    #[test]
    fn old_files_without_genperf_priority_keep_it_off() {
        // The field arrived after older state files were written; the
        // serde default keeps them loading with the boost off.
        let saved: Saved = serde_json::from_str(r#"{"genperf_prefetch":true}"#).unwrap();
        assert!(!saved.genperf_priority);
        assert!(saved.genperf_prefetch);
    }

    #[test]
    fn old_files_without_engine_limit_measure_only() {
        // 0 means the job measures the engine's peak without limiting it.
        let saved: Saved = serde_json::from_str(r#"{"engine":"external"}"#).unwrap();
        assert_eq!(saved.engine_limit_mib, 0);
        assert_eq!(saved.engine, EngineChoice::External);
    }

    #[test]
    fn judged_peak_prefers_the_operating_system() {
        let mut record = ProofRecord {
            when: 0,
            limit_mib: 16,
            outcome: Outcome::Fit,
            enforced: true,
            process_peak: Some(10),
            owner_peak: Some(7),
            weights: 4,
            kv: 1,
            activations: 2,
            tokens: 8,
            seconds: 1.0,
            answer: String::new(),
            model_name: String::new(),
            model_bytes: 100,
            model_sha256: String::new(),
            machine: String::new(),
            detail: String::new(),
            external: None,
        };
        assert_eq!(record.peak(), Some(10));
        record.enforced = false;
        assert_eq!(record.peak(), Some(7));
    }
}
