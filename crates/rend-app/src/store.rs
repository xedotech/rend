//! Everything the app remembers between runs. eframe writes it to its
//! per-user data folder; nothing here leaves the computer.

use rend_core::paths;
use serde::{Deserialize, Serialize};

pub const MAX_SESSIONS: usize = 8;
pub const MAX_HISTORY: usize = 20;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum View {
    #[default]
    Start,
    Chat,
    Models,
    Proof,
    GenPerf,
    Settings,
}

impl View {
    pub const ALL: [View; 6] = [
        View::Start,
        View::Chat,
        View::Models,
        View::Proof,
        View::GenPerf,
        View::Settings,
    ];

    pub fn label(self) -> &'static str {
        match self {
            View::Start => "Start here",
            View::Chat => "Chat",
            View::Models => "Models",
            View::Proof => "Proof",
            View::GenPerf => "GenPerf",
            View::Settings => "Settings",
        }
    }

    pub fn hint(self) -> &'static str {
        match self {
            View::Start => "Setup",
            View::Chat => "Ask the local model",
            View::Models => "Get or choose a model",
            View::Proof => "What memory was used",
            View::GenPerf => "Launch file-heavy apps",
            View::Settings => "Engine, theme, license",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum ThemeChoice {
    #[default]
    System,
    Dark,
    Light,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum EngineChoice {
    /// Rend's own experimental decoder, inside the app.
    #[default]
    Rend,
    /// A llama.cpp executable whose memory Rend does not manage.
    External,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum Role {
    User,
    RendEngine,
    External,
}

impl Role {
    pub fn label(self) -> &'static str {
        match self {
            Role::User => "You",
            Role::RendEngine => "Rend engine · experimental",
            Role::External => "llama.cpp · external",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Turn {
    pub role: Role,
    pub text: String,
    #[serde(default)]
    pub meta: String,
    #[serde(default)]
    pub failed: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Session {
    pub title: String,
    pub updated: u64,
    pub turns: Vec<Turn>,
}

impl Session {
    pub fn display_title(&self) -> &str {
        if self.title.is_empty() {
            "New chat"
        } else {
            &self.title
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum Outcome {
    Fit,
    DidNotFit,
    Failed,
}

/// One live Proof run, kept for history and for the saved report.
#[derive(Clone, Debug, Serialize, Deserialize)]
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

    pub fn untracked(&self) -> u64 {
        match (self.enforced, self.process_peak, self.owner_peak) {
            (true, Some(process), Some(owner)) => process.saturating_sub(owner),
            _ => 0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Saved {
    pub view: View,
    pub theme: ThemeChoice,
    pub text_scale: f32,
    pub model: String,
    pub models_dir: String,
    pub reports_dir: String,
    pub engine: EngineChoice,
    pub external_engine: String,
    pub answer_tokens: u32,
    pub temperature: f32,
    /// External engine profile: `laptop-8g` (true) or `double-capacity`.
    pub less_memory: bool,
    pub chat_limit_mib: u32,
    pub proof_limit_mib: u32,
    pub sessions: Vec<Session>,
    pub active: usize,
    pub first_answer_done: bool,
    pub proof_done: bool,
    pub history: Vec<ProofRecord>,
    pub genperf_program: String,
    pub genperf_file: String,
    pub genperf_prefetch: bool,
    pub watch_dir: String,
}

impl Default for Saved {
    fn default() -> Self {
        Self {
            view: View::Start,
            theme: ThemeChoice::System,
            text_scale: 1.0,
            model: String::new(),
            models_dir: paths::models_dir().display().to_string(),
            reports_dir: default_reports_dir(),
            engine: EngineChoice::Rend,
            external_engine: String::new(),
            answer_tokens: 128,
            temperature: 0.7,
            less_memory: true,
            chat_limit_mib: 16,
            proof_limit_mib: 16,
            sessions: Vec::new(),
            active: 0,
            first_answer_done: false,
            proof_done: false,
            history: Vec::new(),
            genperf_program: String::new(),
            genperf_file: String::new(),
            genperf_prefetch: cfg!(target_os = "linux"),
            watch_dir: String::new(),
        }
    }
}

impl Saved {
    /// Adds an empty chat, removing the oldest beyond the limit of eight.
    pub fn new_session(&mut self, now: u64) {
        if self
            .sessions
            .get(self.active)
            .is_some_and(|s| s.turns.is_empty())
        {
            return;
        }
        self.sessions.push(Session {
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
            self.sessions.push(Session {
                updated: now,
                ..Default::default()
            });
        }
        self.active = self.active.min(self.sessions.len() - 1);
        &mut self.sessions[self.active]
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
}

fn default_reports_dir() -> String {
    let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"));
    home.map(|h| std::path::PathBuf::from(h).join("Documents").join("Rend"))
        .unwrap_or_else(|| paths::data_dir().join("reports"))
        .display()
        .to_string()
}

pub fn session_title(text: &str) -> String {
    let line = text.lines().next().unwrap_or("").trim();
    let mut title: String = line.chars().take(40).collect();
    if line.chars().count() > 40 {
        title.push('…');
    }
    title
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_at_most_eight_chats_and_reuses_an_empty_one() {
        let mut saved = Saved::default();
        for i in 0..12 {
            saved.new_session(i);
            saved.active_session(i).turns.push(Turn {
                role: Role::User,
                text: format!("question {i}"),
                meta: String::new(),
                failed: false,
            });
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
            session_title(&"x".repeat(50)),
            format!("{}…", "x".repeat(40))
        );
    }

    #[test]
    fn saved_state_round_trips_and_tolerates_missing_fields() {
        let restored: Saved = serde_json::from_str(r#"{"model":"a.gguf"}"#).unwrap();
        assert_eq!(restored.model, "a.gguf");
        assert_eq!(restored.answer_tokens, 128);
        let text = serde_json::to_string(&restored).unwrap();
        let again: Saved = serde_json::from_str(&text).unwrap();
        assert_eq!(again.chat_limit_mib, 16);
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
        };
        assert_eq!((record.peak(), record.untracked()), (Some(10), 3));
        record.enforced = false;
        assert_eq!((record.peak(), record.untracked()), (Some(7), 0));
    }
}
