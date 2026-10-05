// A browser-only stand-in for the Rust backend, used by `npm run dev`.
// The numbers come from the 2026-10-03 run in docs/evidence; they are
// examples for previewing the UI, never shown inside the real app.

import type { ChatPush, Diagnosis, Library, Progress, ProofRecord, Snapshot } from "./types";

type Handler = (payload: unknown) => void;
const handlers = new Map<string, Set<Handler>>();
const emit = (event: string, payload: unknown) => handlers.get(event)?.forEach((h) => h(payload));

const now = () => Math.floor(Date.now() / 1000);
const MiB = 1024 * 1024;

const record = (ago: number, limit: number, outcome: ProofRecord["outcome"], process: number | null, owner: number | null): ProofRecord => ({
  when: now() - ago,
  limit_mib: limit,
  outcome,
  enforced: true,
  process_peak: process,
  owner_peak: owner,
  weights: owner ? 262144 : 0,
  kv: owner ? 98304 : 0,
  activations: owner ? 612336 : 0,
  tokens: owner ? 4 : 0,
  seconds: owner ? 9.7 : 0,
  answer: owner ? " Paris, and it" : "",
  model_name: "qwen2.5-0.5b-instruct-q3_k_m.gguf",
  model_bytes: 432041824,
  model_sha256: "590d2479d401db206fe12a4562294d2de6211e06338a6e34fbad64b32f1469d0",
  machine: "Windows 11 · 8 GB · 4 cores",
  detail: outcome === "did_not_fit" ? "The answer needed more memory than the limit allowed." : "",
  // Real observed shape: llama.cpp dies at load under tight commit caps
  // (CPU_REPACK), completes when the cap leaves it room.
  external:
    limit < 512
      ? { engine: "llama.cpp", completed: false, process_peak: 125489152, seconds: 2.3, detail: "unable to allocate CPU_REPACK buffer" }
      : { engine: "llama.cpp", completed: true, process_peak: 412000000, seconds: 5.2, detail: "" },
});

const fresh = new URLSearchParams(location.search).has("fresh");

const state: Snapshot = {
  saved: {
    theme: "system",
    model: fresh ? "" : "C:\\Users\\you\\AppData\\Local\\Rend\\models\\qwen2.5-0.5b-instruct-q3_k_m.gguf",
    models_dir: "C:\\Users\\you\\AppData\\Local\\Rend\\models",
    reports_dir: "C:\\Users\\you\\Documents\\Rend",
    engine: "rend",
    external_engine: "",
    answer_tokens: 128,
    temperature: 0.7,
    less_memory: true,
    chat_ctx: 0,
    engine_limit_mib: 0,
    chat_limit_mib: 16,
    proof_limit_mib: 16,
    panel_open: true,
    sessions: fresh
      ? []
      : [
          { id: 1, title: "What is 17 × 23?", updated: now() - 4000, turns: [
            { role: "user", text: "What is 17 × 23?", meta: "", failed: false },
            { role: "rend_engine", text: "To calculate 17 × 23, multiply 17 by 3 and add 17 × 20…", meta: "104 tokens · 2 min 35 s · held at most 2.3 MiB", failed: false },
          ] },
          { id: 2, title: "Planets and haiku", updated: now() - 30, turns: [
            { role: "user", text: "Name three planets in our solar system.", meta: "", failed: false },
            { role: "rend_engine", text: "The three planets in our solar system are Mercury, Venus, and Earth.", meta: "15 tokens · 38.8 s · held at most 1.2 MiB", failed: false },
            { role: "user", text: "Name three planets in our solar system.", meta: "", failed: false },
            { role: "external", text: "The three planets in our solar system are Mercury, Venus, and Earth.", meta: "9 tokens · 0.5 s · 26.0 tok/s · peak 412 MiB (llama.cpp)", failed: false },
          ] },
        ],
    active: fresh ? 0 : 1,
    first_answer_done: !fresh,
    proof_done: !fresh,
    history: fresh ? [] : [record(7200, 2048, "fit", 10866688, 972784), record(3000, 8, "did_not_fit", 8306688, null), record(120, 16, "fit", 10838016, 972784)],
    genperf_program: "",
    genperf_file: "",
    genperf_prefetch: false,
    genperf_priority: false,
    watch_dir: "",
  },
  machine: { os: "Windows 11", ram_bytes: 8_482_000_000, cores: 4, enforces_limits: true },
  model: fresh
    ? null
    : { path: "C:\\Users\\you\\AppData\\Local\\Rend\\models\\qwen2.5-0.5b-instruct-q3_k_m.gguf", name: "qwen2.5-0.5b-instruct-q3_k_m.gguf", bytes: 432041824, describe: "Qwen2 · Q3_K_M", is_model: true, runs_in_rend: true },
  engine: {
    external: fresh ? null : "C:\\Users\\you\\AppData\\Local\\Rend\\engine\\b11160\\llama-completion.exe",
    source: fresh ? "none" : "bundled",
    env_stale: null,
    can_install: true,
  },
  steps: fresh ? [false, false, false, false] : [true, true, true, true],
  running: { chat_session: null, proof: false, download: false, engine_install: false },
  memory: fresh ? null : { now: 0, peak: 1258291, limit: 16 * MiB, weights: 262144, kv: 389120, activations: 612336, tokens: 15, seconds: 38.8, running: false },
  memory_session: fresh ? null : 2,
  license: "none",
  platform: "windows",
  version: "0.1.0",
  boost_running: false,
};

const library: Library = {
  dir: state.saved.models_dir,
  files: fresh
    ? []
    : [
        { path: state.saved.model, name: "qwen2.5-0.5b-instruct-q3_k_m.gguf", bytes: 432041824, describe: "Qwen2 · Q3_K_M", is_model: true, runs_in_rend: true },
        { path: "C:\\models\\llama-3.2-1b-instruct-q4_k_m.gguf", name: "llama-3.2-1b-instruct-q4_k_m.gguf", bytes: 807694464, describe: "Llama · Q4_K_M", is_model: true, runs_in_rend: false },
      ],
  curated: {
    name: "Qwen2.5 0.5B Instruct",
    file: "qwen2.5-0.5b-instruct-q3_k_m.gguf",
    source: "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
    revision: "9217f5db79a29953eb74d5343926648285ec7e67",
    bytes: 432041824,
    sha256: "590d2479d401db206fe12a4562294d2de6211e06338a6e34fbad64b32f1469d0",
    path: state.saved.model,
    downloaded: !fresh,
  },
};

const clone = <T>(value: T): T => JSON.parse(JSON.stringify(value));

// An illustrative old laptop: spinning C: drive, 8 GB, power saver on
// battery. Numbers stand in for a real scan so the This PC view can be
// previewed; they're not measurements, like the rest of this mock.
const mockDiagnosis: Diagnosis = {
  schema: 1,
  when_unix: now() - 3,
  duration_ms: 614,
  platform: "windows",
  supported: true,
  os: { name: "Windows 11", build: 22631, arch: "x86_64" },
  cpu: {
    name: "Intel(R) Core(TM) i5-7200U CPU @ 2.50GHz",
    logical: 4,
    physical: 2,
    features: { sse4_2: true, avx: true, avx2: true, avx512f: false, fma: true },
    base_mhz: 2500,
    max_mhz_now: 800,
    load_pct: 34,
  },
  memory: {
    total_bytes: 8_589_934_592,
    available_bytes: 3_046_400_000,
    load_pct: 63,
    commit_bytes: 9_800_000_000,
    commit_limit_bytes: 16_600_000_000,
    pagefiles: ["C:\\pagefile.sys"],
  },
  volumes: [
    {
      drive: "C:",
      kind: "fixed",
      filesystem: "NTFS",
      media: "hdd",
      bus: "sata",
      model: "WDC WD10JPVX-08JC3T5",
      total_bytes: 499_289_948_160,
      free_bytes: 40_000_000_000,
      system_drive: true,
    },
    {
      drive: "D:",
      kind: "removable",
      filesystem: "exFAT",
      media: "ssd",
      bus: "usb",
      model: "SanDisk Ultra",
      total_bytes: 31_000_000_000,
      free_bytes: 18_000_000_000,
      system_drive: false,
    },
  ],
  gpus: [
    {
      name: "Intel(R) HD Graphics 620",
      driver: "27.20.100.9664",
      driver_date: "4/19/2021",
      vendor: "intel",
      dedicated_bytes: null,
    },
  ],
  power: { on_battery: true, battery_pct: 34, scheme: "power_saver", scheme_name: "Power saver" },
  runtime: { webview2: true, elevated: false },
  startup: { total: 17, enabled: 12, names: ["OneDrive", "Teams", "Spotify", "Steam", "Adobe Updater", "Skype", "Discord", "Epic Games Launcher"] },
  current: {
    cpu_pct: 34,
    processes: 118,
    top_cpu: [
      { name: "chrome.exe", cpu_pct: 12.4 },
      { name: "Rend.exe", cpu_pct: 6.1 },
      { name: "OneDrive.exe", cpu_pct: 3.2 },
    ],
    top_memory: [
      { name: "chrome.exe", bytes: 1_450_000_000 },
      { name: "MsMpEng.exe", bytes: 420_000_000 },
      { name: "explorer.exe", bytes: 180_000_000 },
    ],
    uptime_hours: 384,
  },
  findings: [
    {
      id: "system_drive_is_hdd",
      severity: "limit",
      title: "The main disk is a spinning hard drive",
      detail: "C: · WDC WD10JPVX-08JC3T5 · sata",
      next: "No setting fixes this; a SATA SSD is the single biggest upgrade for this PC.",
    },
    {
      id: "ram_8gb_class",
      severity: "check",
      title: "8 GB leaves little room once a browser and an app are open",
      detail: "Several heavy programs at once will push memory to the disk.",
      next: "Close programs you're not using. If this PC allows it, adding memory helps everything at once.",
    },
    {
      id: "cpu_speed_capped",
      severity: "check",
      title: "The processor is running near 800 MHz of 2500 MHz — heat or power saving",
      detail: "The measured top speed is far under the rated base clock.",
      next: "If it stays low while plugged in and cool, check the power mode.",
    },
    {
      id: "power_saver_scheme",
      severity: "check",
      title: "Windows is in Power saver — performance is deliberately capped",
      detail: "The active power plan trades speed for battery.",
      next: "Switch to Balanced in Settings → System → Power & battery when you need full speed.",
    },
    {
      id: "disk_space_low",
      severity: "check",
      title: "Drive C: is nearly full",
      detail: "40 GB free of 465 GB.",
      next: "Windows and apps need spare room; freeing space prevents stalls.",
    },
    {
      id: "startup_crowded",
      severity: "check",
      title: "12 apps start with Windows",
      detail: "Including OneDrive, Teams, Spotify.",
      next: "Turning off the ones you don't need shortens start-up (Settings → Apps → Startup).",
    },
    {
      id: "on_battery",
      severity: "note",
      title: "Running on battery with 34% left",
      detail: "Many laptops slow down on battery.",
      next: "Plug in for full speed.",
    },
    {
      id: "gpu_driver_old",
      severity: "note",
      title: "Graphics driver from 2021",
      detail: "Intel(R) HD Graphics 620 · driver 27.20.100.9664",
      next: "A driver update from the PC maker or the chip vendor can fix glitches.",
    },
    {
      id: "gpu_no_dedicated",
      severity: "note",
      title: "No dedicated GPU memory — games and Rend's AI run on the CPU/integrated graphics",
      detail: "Graphics shares ordinary memory with everything else.",
      next: "Normal for thin laptops; it limits heavy 3D and AI work.",
    },
    {
      id: "uptime_long",
      severity: "note",
      title: "This PC has been on for 16 days",
      detail: "Pending updates and leftover processes accumulate.",
      next: "A restart often clears odd slowness.",
    },
  ],
  notes: [
    "Temperatures are not readable without admin or vendor tools on Windows; the CPU speed reading is the only throttle signal.",
    "Rend is not running as administrator — some sensors stay hidden.",
  ],
};

// The live streaming interval, so `stop` can halt it like the real stop flag.
let chatTimer: ReturnType<typeof setInterval> | undefined;
let proofTimer: ReturnType<typeof setTimeout> | undefined;
let downloadTimer: ReturnType<typeof setInterval> | undefined;
let engineTimer: ReturnType<typeof setInterval> | undefined;
let nextId = 3;
const MAX_SESSIONS = 8;

function streamAnswer(session: number, answer: string) {
  let read = 0;
  const total = 16;
  const prompt = setInterval(() => {
    read += 1;
    emit("chat", { type: "prompt", session, read, total } satisfies ChatPush);
    if (read >= total) {
      clearInterval(prompt);
      const words = answer.split(" ");
      let i = 0;
      chatTimer = setInterval(() => {
        emit("chat", { type: "text", session, text: (i ? " " : "") + words[i], tokens: i + 1 } satisfies ChatPush);
        // Only the Rend engine reports memory; llama.cpp has no tracker.
        if (state.saved.engine === "rend") {
          emit("chat", { type: "memory", session, memory: { now: 900000, peak: 1258291, limit: 16 * MiB, weights: 262144, kv: 60000 + i * 20000, activations: 612336, tokens: i + 1, seconds: 3 + i, running: true } } satisfies ChatPush);
        }
        i += 1;
        if (i >= words.length) {
          clearInterval(chatTimer);
          chatTimer = undefined;
          const s = state.saved.sessions.find((x) => x.id === session);
          const external = state.saved.engine !== "rend";
          s?.turns.push({
            role: external ? "external" : "rend_engine",
            text: answer,
            meta: external
              ? `${words.length} tokens · ${(words.length / 26).toFixed(1)} s · 26.0 tok/s · peak 412 MiB (llama.cpp)`
              : `${words.length} tokens · ${words.length + 3} s · held at most 1.2 MiB`,
            failed: false,
          });
          state.running.chat_session = null;
          emit("chat", { type: "done", session } satisfies ChatPush);
          emit("state", null);
        }
      }, 140);
    }
  }, 90);
  chatTimer = prompt;
}

export const mock = {
  on<T>(event: string, handler: (payload: T) => void) {
    const set = handlers.get(event) ?? new Set();
    set.add(handler as Handler);
    handlers.set(event, set);
    return () => set.delete(handler as Handler);
  },
  async call<T>(command: string, args: Record<string, unknown> = {}): Promise<T> {
    await new Promise((r) => setTimeout(r, 30));
    const s = state.saved;
    switch (command) {
      case "snapshot":
        break;
      case "update_settings":
        Object.assign(s, args.patch as object);
        break;
      case "new_chat": {
        const active = s.sessions[s.active];
        if (!active || active.turns.length) {
          s.sessions.push({ id: nextId++, title: "", updated: now(), turns: [] });
          while (s.sessions.length > MAX_SESSIONS) s.sessions.shift();
          s.active = s.sessions.length - 1;
        }
        break;
      }
      case "select_chat": {
        const index = s.sessions.findIndex((x) => x.id === args.id);
        if (index >= 0) s.active = index;
        break;
      }
      case "rename_chat": {
        const chat = s.sessions.find((x) => x.id === args.id);
        if (chat) chat.title = String(args.title);
        break;
      }
      case "delete_chat":
        s.sessions = s.sessions.filter((x) => x.id !== args.id);
        s.active = Math.max(0, Math.min(s.active, s.sessions.length - 1));
        break;
      case "send": {
        if (!s.model) throw "Choose a model first. Chat needs a model file on this PC.";
        if (state.running.chat_session !== null) throw "An answer is already being written.";
        if (!s.sessions.length) s.sessions.push({ id: nextId++, title: "", updated: now(), turns: [] });
        const chat = s.sessions[s.active];
        const text = String(args.text);
        if (!chat.title) chat.title = text.slice(0, 48);
        chat.turns.push({ role: "user", text, meta: "", failed: false });
        state.running.chat_session = chat.id;
        streamAnswer(chat.id, "Small computers fit in a palm, hum through the night, and still answer.");
        break;
      }
      case "stop": {
        if (chatTimer !== undefined) {
          clearInterval(chatTimer);
          chatTimer = undefined;
        }
        const running = state.running.chat_session;
        state.running.chat_session = null;
        if (running !== null) {
          emit("chat", { type: "done", session: running } satisfies ChatPush);
          emit("state", null);
        }
        return undefined as T;
      }
      case "library":
        return clone(library) as T;
      case "use_model": {
        s.model = String(args.path);
        const row = library.files.find((f) => f.path === s.model);
        state.model = row
          ? { path: row.path, name: row.name, bytes: row.bytes, describe: row.describe, is_model: row.is_model, runs_in_rend: row.runs_in_rend }
          : { path: s.model, name: s.model.split(/[\\/]/).pop() ?? s.model, bytes: 0, describe: "Model file", is_model: true, runs_in_rend: false };
        break;
      }
      case "delete_model": {
        library.files = library.files.filter((f) => f.path !== args.path);
        if (s.model === args.path) {
          s.model = "";
          state.model = null;
        }
        break;
      }
      case "download_model": {
        if (state.running.download || library.curated.downloaded) break;
        state.running.download = true;
        const total = library.curated.bytes;
        let got = 0;
        downloadTimer = setInterval(() => {
          got += Math.ceil(total / 16);
          if (got >= total) {
            clearInterval(downloadTimer);
            downloadTimer = undefined;
            state.running.download = false;
            library.curated.downloaded = true;
            s.model = library.curated.path;
            state.model = { path: s.model, name: library.curated.file, bytes: library.curated.bytes, describe: "Qwen2 · Q3_K_M", is_model: true, runs_in_rend: true };
            emit("download", { type: "done", ok: true, message: "Downloaded Qwen2.5 0.5B Instruct." } satisfies Progress);
            emit("state", null);
          } else {
            emit("download", { type: "progress", bytes: got, total } satisfies Progress);
          }
        }, 200);
        break;
      }
      case "cancel_download": {
        if (downloadTimer !== undefined) {
          clearInterval(downloadTimer);
          downloadTimer = undefined;
        }
        if (state.running.download) {
          state.running.download = false;
          emit("download", { type: "done", ok: false, message: "Download canceled." } satisfies Progress);
          emit("state", null);
        }
        return undefined as T;
      }
      case "install_engine": {
        // A re-check on an installed engine answers straight away.
        if (state.engine.external || state.running.engine_install) break;
        state.running.engine_install = true;
        const total = 19 * MiB;
        let got = 0;
        engineTimer = setInterval(() => {
          got += Math.ceil(total / 12);
          if (got >= total) {
            clearInterval(engineTimer);
            engineTimer = undefined;
            state.running.engine_install = false;
            state.engine.external = "C:\\Users\\you\\AppData\\Local\\Rend\\engine\\b11160\\llama-completion.exe";
            state.engine.source = "bundled";
            emit("engine", { type: "done", ok: true, message: "llama.cpp installed." } satisfies Progress);
            emit("state", null);
          } else {
            emit("engine", { type: "progress", bytes: got, total } satisfies Progress);
          }
        }, 220);
        break;
      }
      case "cancel_engine": {
        if (engineTimer !== undefined) {
          clearInterval(engineTimer);
          engineTimer = undefined;
        }
        if (state.running.engine_install) {
          state.running.engine_install = false;
          emit("engine", { type: "done", ok: false, message: "Install canceled." } satisfies Progress);
          emit("state", null);
        }
        return undefined as T;
      }
      case "apply_boost":
        // Windows arm: the power-plan assist toggles and reports honestly.
        state.boost_running = !!args.on;
        emit("state", null);
        return (args.on
          ? "Silent Boost on: power plan balanced → high_performance (restore point saved)"
          : "Silent Boost off: power plan restored to balanced") as T;
      case "save_report":
        return `Saved to ${args.path}` as T;
      case "import_license":
        state.license = "unverified";
        break;
      case "open_folder":
      case "show_in_folder":
        return undefined as T;
      case "reset_setup":
        s.first_answer_done = false;
        s.proof_done = false;
        break;
      case "proof_summary":
        return "Rend live Proof\nFit inside a 16 MiB limit (enforced by a Windows Job Object)." as T;
      case "structural_check":
        if (state.running.proof && args.kind !== "graphics") throw "Stop the running test first.";
        return "Rend DRAM GREEN: CM 412.00x; peak 1048576 / limit 1048576 bytes. Method: file-window structural scan." as T;
      case "launch_app":
        return "Opened darktable.exe." as T;
      case "diagnose": {
        // Slow enough that the scanning state shows in previews.
        await new Promise((r) => setTimeout(r, 400));
        return clone(mockDiagnosis) as T;
      }
      case "save_diagnosis":
        return `Saved to ${args.path}` as T;
      case "run_proof": {
        state.running.proof = true;
        const stages = ["Fingerprinting the model file…", `Answering a short prompt inside a ${s.proof_limit_mib} MiB limit…`];
        stages.forEach((text, i) => setTimeout(() => emit("proof", { type: "stage", text }), 400 + i * 900));
        proofTimer = setTimeout(() => {
          proofTimer = undefined;
          state.running.proof = false;
          s.history.push(record(0, s.proof_limit_mib, s.proof_limit_mib >= 16 ? "fit" : "did_not_fit", s.proof_limit_mib >= 16 ? 10838016 : s.proof_limit_mib * MiB, s.proof_limit_mib >= 16 ? 972784 : null));
          emit("proof", { type: "done" });
          emit("state", null);
        }, 2600);
        break;
      }
      case "stop_proof": {
        if (proofTimer !== undefined) {
          clearTimeout(proofTimer);
          proofTimer = undefined;
        }
        if (state.running.proof) {
          state.running.proof = false;
          emit("proof", { type: "done" });
          emit("state", null);
        }
        return undefined as T;
      }
      default:
        break;
    }
    return clone(state) as T;
  },
};
