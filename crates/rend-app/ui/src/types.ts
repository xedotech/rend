// Mirrors the serde shapes in src/store.rs, src/app.rs and src/commands.rs.

export type Role = "user" | "rend_engine" | "external" | "unknown";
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

export interface ExternalCapRun {
  engine: string;
  completed: boolean;
  process_peak: number | null;
  seconds: number;
  detail: string;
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
  external: ExternalCapRun | null;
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
  chat_ctx: number;
  engine_limit_mib: number;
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
  genperf_priority: boolean;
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
  engine: {
    external: string | null;
    source: "chosen" | "env" | "bundled" | "none";
    env_stale: string | null;
    can_install: boolean;
  };
  steps: [boolean, boolean, boolean, boolean];
  running: { chat_session: number | null; proof: boolean; download: boolean; engine_install: boolean };
  memory: Memory | null;
  memory_session: number | null;
  license: "none" | "unverified";
  platform: "windows" | "macos" | "linux";
  version: string;
  boost_running: boolean;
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

export type View = "chat" | "proof" | "models" | "launch" | "settings" | "pc";

// Mirrors rend-core's diagnose::Report JSON (schema 1).
export interface Diagnosis {
  schema: number;
  when_unix: number;
  duration_ms: number;
  platform: string;
  supported: boolean;
  os: { name: string; build: number | null; arch: string };
  cpu: {
    name: string;
    logical: number;
    physical: number | null;
    features: { sse4_2: boolean; avx: boolean; avx2: boolean; avx512f: boolean; fma: boolean };
    base_mhz: number | null;
    max_mhz_now: number | null;
    load_pct: number | null;
  };
  memory: {
    total_bytes: number | null;
    available_bytes: number | null;
    load_pct: number | null;
    commit_bytes: number | null;
    commit_limit_bytes: number | null;
    pagefiles: string[];
  };
  volumes: {
    drive: string;
    kind: string;
    filesystem: string;
    media: string;
    bus: string;
    model: string | null;
    total_bytes: number;
    free_bytes: number;
    system_drive: boolean;
  }[];
  gpus: {
    name: string;
    driver: string | null;
    driver_date: string | null;
    vendor: string;
    dedicated_bytes: number | null;
  }[];
  power: { on_battery: boolean | null; battery_pct: number | null; scheme: string; scheme_name: string | null };
  runtime: { webview2: boolean; elevated: boolean | null };
  startup: { total: number | null; enabled: number | null; names: string[] };
  current: {
    cpu_pct: number | null;
    processes: number | null;
    top_cpu: { name: string; cpu_pct: number }[];
    top_memory: { name: string; bytes: number }[];
    uptime_hours: number | null;
  };
  findings: { id: string; severity: "limit" | "check" | "note"; title: string; detail: string; next: string }[];
  notes: string[];
}
