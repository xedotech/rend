import { Check, Circle, Copy, PanelRight, RotateCcw } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { pickFile } from "../api";
import { Composer } from "../components/Composer";
import { Logo, TopBar } from "../components/chrome";
import { Button, cx, Gauge, IconButton, Pill, Stack, Swatch } from "../components/ui";
import { bytes, seconds } from "../format";
import { useUI } from "../store";
import type { Memory, Turn } from "../types";

const SUGGESTIONS = ["Name three planets in our solar system.", "In one sentence, what does a memory limit do?", "Write a haiku about a small computer."];

function Steps() {
  const { snap, setView } = useUI();
  if (!snap) return null;
  const labels: [string, () => void][] = [
    ["Model", () => setView("models")],
    ["Engine", () => setView("settings")],
    ["First answer", () => undefined],
    ["Proof", () => setView("proof")],
  ];
  return (
    <div className="flex gap-5 font-mono text-[12px] text-text-3" aria-label="Setup">
      {labels.map(([label, go], i) => (
        <button key={label} type="button" onClick={go} className={cx("inline-flex items-center gap-1.5 transition-colors hover:text-text", snap.steps[i] && "text-text-2")}>
          {snap.steps[i] ? <Check size={13} strokeWidth={2} /> : <Circle size={11} strokeWidth={1.75} />}
          {label}
        </button>
      ))}
    </div>
  );
}

/** One quiet line of what Rend knows about this machine — facts only. */
function MachineLine() {
  const { snap, diagnosis, scanning, setView } = useUI();
  if (!snap) return null;
  const facts: string[] = [];
  const cpu = diagnosis?.cpu.name
    .replace(/\s*\((?:R|TM|C)\)\s*/gi, " ")
    .replace(/\bCPU\b/g, "")
    .replace(/@.*$/, "")
    .replace(/\s+/g, " ")
    .trim();
  if (cpu) facts.push(cpu);
  else if (snap.machine.cores > 0) facts.push(`${snap.machine.cores} cores`);
  const ram = snap.machine.ram_bytes ?? diagnosis?.memory.total_bytes ?? null;
  if (ram) facts.push(bytes(ram));
  if (diagnosis && diagnosis.gpus.length > 0) {
    const dedicated = diagnosis.gpus.find((g) => (g.dedicated_bytes ?? 0) > 0);
    facts.push(dedicated?.dedicated_bytes ? `${bytes(dedicated.dedicated_bytes)} dedicated GPU` : "no dedicated GPU");
  }
  facts.push(snap.saved.engine === "rend" ? "Rend engine ready" : snap.engine.external ? "llama.cpp ready" : "llama.cpp not set up");
  return (
    <div className="flex flex-wrap items-center justify-center gap-x-2 font-mono text-[11.5px] text-text-3">
      <span>{facts.join(" · ")}</span>
      {!diagnosis && (
        <>
          <span aria-hidden>·</span>
          {scanning ? (
            <span>Scanning…</span>
          ) : (
            <button type="button" onClick={() => setView("pc")} className="text-text-2 underline underline-offset-2 transition-colors hover:text-text">
              Scan this PC
            </button>
          )}
        </>
      )}
    </div>
  );
}

function Hero() {
  const { snap, setDraft, act, setView } = useUI();
  if (!snap) return null;
  const hasModel = !!snap.model?.is_model;
  return (
    <div className="flex flex-1 flex-col items-center justify-center gap-7 px-8 pb-16">
      <div className="flex flex-col items-center gap-4 text-center">
        <span className="text-text"><Logo size={30} /></span>
        <h1 className="text-[27px] font-medium tracking-[-0.035em]">{snap.steps.every(Boolean) ? "What should Rend answer?" : "Run it locally. See what it costs."}</h1>
        <MachineLine />
      </div>
      <div className="w-full max-w-[640px]">
        <Composer placeholder="Ask Rend anything" autoFocus />
      </div>
      {hasModel ? (
        <div className="flex max-w-[640px] flex-wrap justify-center gap-2">
          {SUGGESTIONS.map((text) => (
            <button key={text} type="button" onClick={() => setDraft(text)} className="h-[30px] rounded-full border border-line-2 px-3.5 text-[12.5px] text-text-2 transition-colors hover:bg-hover hover:text-text">
              {text}
            </button>
          ))}
        </div>
      ) : (
        <div className="flex flex-wrap items-center justify-center gap-2 text-[13px] text-text-2">
          <span>No model yet.</span>
          <Button variant="solid" size="sm" onClick={() => { setView("models"); void act("download_model"); }}>
            Download Qwen 0.5B · 412 MiB
          </Button>
          <Button
            size="sm"
            onClick={async () => {
              const path = await pickFile("Choose a model file", [{ name: "Model files", extensions: ["gguf"] }], snap.saved.models_dir);
              if (path) void act("use_model", { path });
            }}
          >
            Choose a file
          </Button>
        </div>
      )}
      <Steps />
    </div>
  );
}

const engineName = (role: Turn["role"]) => (role === "external" ? "llama.cpp" : "Rend engine");

/** Reasoning models (Qwen3) write `<think>…</think>` before the answer. */
function splitThinking(text: string): { thinking: string | null; answer: string; done: boolean } {
  const start = text.indexOf("<think>");
  const close = text.indexOf("</think>");
  // With thinking switched off the model may still close the empty block.
  if (close !== -1 && (start === -1 || start > close)) {
    const before = text.slice(0, close).trim();
    return { thinking: before || null, answer: text.slice(close + 8).trim(), done: true };
  }
  if (start === -1 || text.slice(0, start).trim()) return { thinking: null, answer: text, done: true };
  const end = text.indexOf("</think>", start);
  if (end === -1) return { thinking: text.slice(start + 7).trim(), answer: "", done: false };
  return { thinking: text.slice(start + 7, end).trim(), answer: text.slice(end + 8).trim(), done: true };
}

function Thinking({ text }: { text: string }) {
  return (
    <details className="group/think text-[13px] text-text-3">
      <summary className="cursor-default list-none select-none hover:text-text-2">Thinking ›</summary>
      <div className="selectable mt-2 whitespace-pre-wrap border-l border-line-2 pl-3 leading-[1.6]">{text}</div>
    </details>
  );
}

function Answer({ turn, onRetry }: { turn: Turn; onRetry?: () => void }) {
  const toast = useUI((s) => s.toast);
  // Stopping is the user's choice, not an error.
  const stopped = turn.failed && turn.meta === "Answer stopped.";
  const { thinking, answer, done } = splitThinking(turn.text);
  return (
    <div className="group flex flex-col gap-2.5">
      {thinking && <Thinking text={thinking} />}
      {answer && <div className="selectable whitespace-pre-wrap text-[14.5px] leading-[1.65]">{answer}</div>}
      {thinking && !done && !turn.failed && (
        <div className="text-[13px] text-text-2">The model was still thinking when it reached the answer length. Raise Answer length in Settings, or ask again.</div>
      )}
      <div className={cx("flex flex-wrap items-center gap-x-3.5 gap-y-1 font-mono text-[11.5px]", turn.failed && !stopped ? "text-bad" : "text-text-3")}>
        <span className={turn.failed ? "text-text-3" : undefined}>{engineName(turn.role)}</span>
        {turn.meta.split(" · ").map((part) => (
          <span key={part}>{part}</span>
        ))}
        <span className="flex gap-1 opacity-0 transition-opacity group-hover:opacity-100">
          {turn.text && (
            <IconButton label="Copy answer" className="h-6 w-6" onClick={() => void navigator.clipboard.writeText(answer || turn.text).then(() => toast("Copied"))}>
              <Copy size={13} />
            </IconButton>
          )}
          {onRetry && (
            <IconButton label="Ask again" className="h-6 w-6" onClick={onRetry}>
              <RotateCcw size={13} />
            </IconButton>
          )}
        </span>
      </div>
    </div>
  );
}

/** True while the window is too narrow to show the memory panel beside the chat. */
function useNarrow() {
  const measure = () => document.documentElement.clientWidth < 1024;
  const [narrow, setNarrow] = useState(measure);
  useEffect(() => {
    // Watches the page itself, so zooming the text counts as narrowing it.
    const observer = new ResizeObserver(() => setNarrow(measure()));
    observer.observe(document.documentElement);
    return () => observer.disconnect();
  }, []);
  return narrow;
}

function MemoryPanel({ overlay }: { overlay?: boolean }) {
  const { snap, memory, stream, setView } = useUI();
  if (!snap) return null;
  const active = snap.saved.sessions[snap.saved.active];
  const live = stream && active && stream.session === active.id ? memory : null;
  const shown: Memory | null = live ?? (snap.memory_session === active?.id ? snap.memory : null);
  return (
    <aside
      className={cx(
        "flex w-[300px] flex-none flex-col gap-5 overflow-y-auto border-l border-line px-[22px] py-5",
        overlay && "rise absolute inset-y-0 right-0 z-20 bg-bg shadow-[-24px_0_60px_-30px_rgba(0,0,0,0.5)]",
      )}
      aria-label="Memory"
    >
      <div className="flex justify-between text-[12px] text-text-3">
        <span>Memory · this answer</span>
        <span>{snap.saved.engine === "rend" ? "Rend's count" : ""}</span>
      </div>
      {snap.saved.engine === "external" ? (
        <p className="text-[13px] leading-relaxed text-text-2">
          {snap.platform === "windows"
            ? snap.saved.engine_limit_mib > 0
              ? `llama.cpp runs as a separate program inside a ${snap.saved.engine_limit_mib} MiB memory limit Rend sets for it — Windows reports the peak under each finished answer.`
              : "llama.cpp runs as a separate program. Rend doesn't limit its memory but does measure it — the peak appears under each finished answer."
            : "llama.cpp runs as a separate program. Rend doesn't manage or measure its memory, so there's nothing to show here."}
        </p>
      ) : !shown ? (
        <p className="text-[13px] leading-relaxed text-text-2">Ask something to see how much memory the answer holds, and in which parts.</p>
      ) : (
        <>
          <div>
            <div className="font-mono text-[30px] font-medium leading-none tracking-[-0.04em]">{bytes(shown.peak)}</div>
            <div className="mt-2 text-[12px] text-text-3">peak of a {bytes(shown.limit)} limit{shown.running ? ` · holding ${bytes(shown.now)} now` : ""}</div>
          </div>
          <div>
            <Gauge used={shown.peak} limit={shown.limit} />
            <div className="mt-2 flex justify-between font-mono text-[10.5px] text-text-3">
              <span>0</span>
              <span>{bytes(shown.limit / 2)}</span>
              <span>{bytes(shown.limit)}</span>
            </div>
          </div>
          <Stack parts={[{ value: shown.weights, tone: "m1" }, { value: shown.activations, tone: "m2" }, { value: shown.kv, tone: "m3" }]} />
          <dl className="grid grid-cols-[1fr_auto] gap-x-3 gap-y-2.5 text-[12.5px]">
            <dt className="flex items-center gap-2 text-text-2"><Swatch tone="m1" />Model parts</dt>
            {/* With the model memory-mapped, its parts are read from the file, not copied into Rend's memory. */}
            <dd className="text-right font-mono text-[12px]" title={shown.weights === 0 ? "Read straight from the model file; the OS can drop those pages when memory is tight." : undefined}>
              {shown.weights === 0 ? "from disk" : bytes(shown.weights)}
            </dd>
            <dt className="flex items-center gap-2 text-text-2"><Swatch tone="m2" />Working memory</dt>
            <dd className="text-right font-mono text-[12px]">{bytes(shown.activations)}</dd>
            <dt className="flex items-center gap-2 text-text-2"><Swatch tone="m3" />Conversation</dt>
            <dd className="text-right font-mono text-[12px]">{bytes(shown.kv)}</dd>
          </dl>
          <div className="h-px bg-line" />
          <dl className="grid grid-cols-[1fr_auto] gap-x-3 gap-y-2.5 text-[12.5px]">
            <dt className="text-text-2">Tokens</dt>
            <dd className="text-right font-mono text-[12px]">{shown.tokens}</dd>
            <dt className="text-text-2">Time</dt>
            <dd className="text-right font-mono text-[12px]">{seconds(shown.seconds)}</dd>
            {shown.tokens > 0 && (
              <>
                <dt className="text-text-2">Speed</dt>
                <dd className="text-right font-mono text-[12px]">{(shown.seconds / shown.tokens).toFixed(1)} s / token</dd>
              </>
            )}
          </dl>
        </>
      )}
      <p className="mt-auto text-[12px] leading-relaxed text-text-3">
        Proof has the operating system cap and measure the whole process.{" "}
        <button type="button" className="text-text-2 underline underline-offset-2 hover:text-text" onClick={() => setView("proof")}>
          Run Proof
        </button>
      </p>
    </aside>
  );
}

export function ChatView() {
  const { snap, stream, memory: liveMemory, act, setDraft } = useUI();
  const scroller = useRef<HTMLDivElement>(null);
  const narrow = useNarrow();
  // On a narrow window the panel slides over the chat and isn't remembered.
  const [overlay, setOverlay] = useState(false);
  useEffect(() => {
    if (!narrow) setOverlay(false);
  }, [narrow]);
  const active = snap?.saved.sessions[snap.saved.active];
  const turns = active?.turns ?? [];
  const runningHere = !!snap && !!active && snap.running.chat_session === active.id;
  const live = stream && active && stream.session === active.id ? stream : null;

  useEffect(() => {
    const el = scroller.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [turns.length, live?.text, runningHere, active?.id]);

  if (!snap) return null;
  if (!active || (turns.length === 0 && !runningHere)) {
    return (
      <>
        <TopBar border={false} />
        <Hero />
      </>
    );
  }
  const panel = narrow ? overlay : snap.saved.panel_open;
  const togglePanel = () => (narrow ? setOverlay(!overlay) : void act("update_settings", { patch: { panel_open: !panel } }));
  const memory = live ? liveMemory : snap.memory_session === active.id ? snap.memory : null;
  return (
    <>
      <TopBar>
        <span data-tauri-drag-region className="min-w-0 flex-1 truncate font-medium">{active.title || "New chat"}</span>
        <Pill tone={snap.saved.engine === "rend" ? "ok" : "off"}>{snap.saved.engine === "rend" ? "Rend engine" : "llama.cpp"}</Pill>
        {snap.saved.engine === "rend" && memory && (
          <Pill mono>
            {bytes(memory.peak)} / {bytes(memory.limit)}
          </Pill>
        )}
        <IconButton label={panel ? "Hide memory panel" : "Show memory panel"} active={panel} onClick={togglePanel}>
          <PanelRight size={16} strokeWidth={1.75} />
        </IconButton>
      </TopBar>
      <div className="relative flex min-h-0 flex-1">
        <div className="flex min-w-0 flex-1 flex-col">
          <div ref={scroller} className="flex-1 overflow-y-auto">
            <div className="mx-auto flex w-full max-w-[720px] flex-col gap-7 px-8 pb-8 pt-9">
              {turns.map((turn, i) =>
                turn.role === "user" ? (
                  <div key={i} className="selectable max-w-[78%] self-end whitespace-pre-wrap rounded-[18px] bg-raised px-[15px] py-2.5 text-[14px]">
                    {turn.text}
                  </div>
                ) : (
                  <Answer
                    key={i}
                    turn={turn}
                    onRetry={turns[i - 1]?.role === "user" && !snap.running.chat_session ? () => { setDraft(turns[i - 1].text); } : undefined}
                  />
                ),
              )}
              {runningHere && (
                <div className="rise flex flex-col gap-2">
                  {live?.text && !splitThinking(live.text).done ? (
                    <span className="shimmer text-[13px]">Thinking…</span>
                  ) : live?.text ? (
                    <div className="selectable whitespace-pre-wrap text-[14.5px] leading-[1.65]">
                      {splitThinking(live.text).answer}
                      <span className="caret ml-0.5 inline-block h-[15px] w-[7px] translate-y-[2px] bg-text" />
                    </div>
                  ) : (
                    <span className="shimmer text-[13px]">
                      {live && live.total > 0 ? `Reading your question · ${live.read} of ${live.total}` : "Starting the engine…"}
                    </span>
                  )}
                </div>
              )}
            </div>
          </div>
          <div className="mx-auto w-full max-w-[720px] px-8 pb-5 pt-2">
            <Composer placeholder="Ask a follow-up" />
            <div className="mt-2 text-center text-[11.5px] text-text-3">
              {snap.saved.engine === "rend"
                ? "Answers each question on its own · runs inside your memory limit"
                : snap.platform === "windows"
                  ? snap.saved.engine_limit_mib > 0
                    ? `llama.cpp · memory limited to ${snap.saved.engine_limit_mib} MiB by Rend`
                    : "llama.cpp · memory measured, not limited by Rend"
                  : "llama.cpp · memory not limited by Rend"}
            </div>
          </div>
        </div>
        {panel && <MemoryPanel overlay={narrow} />}
      </div>
    </>
  );
}
