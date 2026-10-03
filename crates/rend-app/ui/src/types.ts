// Mirrors the serde shapes in src/store.rs, src/app.rs and src/commands.rs.

export type Role = "user" | "rend_engine" | "external";
export type Engine = "rend" | "external";
export type Theme = "system" | "dark" | "light";
export type Outcome = "fit" | "did_not_fit" | "failed";

export interface Turn {
  role: Role;
  text: string;
  meta: string;
  failed: boolean;
}

export interface Session {
  id: number;
  title: string;
  updated: number;
  turns: Turn[];
}

export interface ProofRecord {
  when: number;
  limit_mib: number;
  outcome: Outcome;
  enforced: boolean;
  process_peak: number | null;
  owner_peak: number | null;
  weights: number;
  kv: number;
  activations: number;
  tokens: number;
  seconds: number;
  answer: string;
  model_name: string;
  model_bytes: number;
  model_sha256: string;
  machine: string;
  detail: string;
}

export interface Saved {
  theme: Theme;
  model: string;
  models_dir: string;
  reports_dir: string;
  engine: Engine;
  external_engine: string;
  answer_tokens: number;
  temperature: number;
  less_memory: boolean;
  chat_limit_mib: number;
  proof_limit_mib: number;
  panel_open: boolean;
  sessions: Session[];
  active: number;
  first_answer_done: boolean;
  proof_done: boolean;
  history: ProofRecord[];
  genperf_program: string;
  genperf_file: string;
  genperf_prefetch: boolean;
  watch_dir: string;
}

export interface Memory {
  now: number;
  peak: number;
  limit: number;
  weights: number;
  kv: number;
  activations: number;
  tokens: number;
  seconds: number;
  running: boolean;
}

export interface ModelInfo {
  path: string;
  name: string;
  bytes: number;
  describe: string;
  is_model: boolean;
  runs_in_rend: boolean;
}

export interface Snapshot {
  saved: Saved;
  machine: { os: string; ram_bytes: number | null; cores: number; enforces_limits: boolean };
  model: ModelInfo | null;
  engine: { external: string | null; can_install: boolean };
  steps: [boolean, boolean, boolean, boolean];
  running: { chat_session: number | null; proof: boolean; download: boolean; engine_install: boolean };
  memory: Memory | null;
  memory_session: number | null;
  license: "none" | "unverified";
  platform: "windows" | "macos" | "linux";
  version: string;
}

export interface ModelRow {
  path: string;
  name: string;
  bytes: number;
  describe: string;
  is_model: boolean;
  runs_in_rend: boolean;
}

export interface Library {
  dir: string;
  files: ModelRow[];
  curated: {
    name: string;
    file: string;
    source: string;
    revision: string;
    bytes: number;
    sha256: string;
    path: string;
    downloaded: boolean;
  };
}

export type ChatPush =
  | { type: "prompt"; session: number; read: number; total: number }
  | { type: "text"; session: number; text: string; tokens: number }
  | { type: "memory"; session: number; memory: Memory }
  | { type: "done"; session: number };

export type ProofPush = { type: "stage"; text: string } | { type: "done" };

export type Progress = { type: "progress"; bytes: number; total: number } | { type: "done"; ok: boolean; message: string };

export type View = "chat" | "proof" | "models" | "launch" | "settings";
