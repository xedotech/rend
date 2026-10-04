import { Box, Copy, Cpu, Gauge as GaugeIcon, Minus, MoreHorizontal, Search, Settings2, Square, SquarePen, X, Zap } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";
import { windowControls } from "../api";
import { ago, shortcut } from "../format";
import { useUI } from "../store";
import type { View } from "../types";
import { cx, Kbd } from "./ui";

export function Logo({ size = 18 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 256 256" aria-hidden>
      <path d="M55 186V70h74c50 0 75 20 75 57 0 29-17 47-48 54l48 5" fill="none" stroke="currentColor" strokeWidth={22} strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function WindowControls() {
  const platform = useUI((s) => s.snap?.platform);
  const [maximized, setMaximized] = useState(false);
  useEffect(() => (platform === "windows" ? windowControls.watchMaximized(setMaximized) : undefined), [platform]);
  if (platform !== "windows") return null;
  const base = "grid h-full w-[46px] place-items-center text-text-2 transition-colors hover:bg-hover hover:text-text";
  return (
    <div className="-mr-4 flex h-full self-stretch">
      <button type="button" aria-label="Minimize" className={base} onClick={windowControls.minimize}>
        <Minus size={15} strokeWidth={1.5} />
      </button>
      <button type="button" aria-label={maximized ? "Restore" : "Maximize"} className={base} onClick={windowControls.toggleMaximize}>
        {maximized ? <Copy size={12} strokeWidth={1.5} className="-scale-x-100" /> : <Square size={12} strokeWidth={1.5} />}
      </button>
      <button type="button" aria-label="Close" className={cx(base, "hover:bg-[#e81123] hover:text-white")} onClick={windowControls.close}>
        <X size={16} strokeWidth={1.5} />
      </button>
    </div>
  );
}

/** The bar across the top of the main area. Empty space drags the window. */
export function TopBar({ children, border = true }: { children?: ReactNode; border?: boolean }) {
  return (
    <div data-tauri-drag-region className={cx("flex h-12 flex-none items-center gap-3 pl-6 pr-4", border && "border-b border-line")}>
      {children ?? <div data-tauri-drag-region className="flex-1 self-stretch" />}
      <WindowControls />
    </div>
  );
}

function NavRow({ icon, label, view, keys, onClick, primary }: { icon: ReactNode; label: string; view?: View; keys?: string; onClick?: () => void; primary?: boolean }) {
  const { view: current, setView } = useUI();
  const on = view !== undefined && current === view;
  return (
    <button
      type="button"
      aria-current={on ? "page" : undefined}
      onClick={onClick ?? (() => view && setView(view))}
      className={cx(
        "flex h-8 w-full items-center gap-2.5 rounded-lg px-2.5 text-left transition-colors",
        on ? "bg-sel text-text" : primary ? "text-text hover:bg-hover" : "text-text-2 hover:bg-hover hover:text-text",
        primary && "font-medium",
      )}
    >
      <span className="flex-none">{icon}</span>
      <span className="min-w-0 flex-1 truncate">{label}</span>
      {keys && <Kbd>{keys}</Kbd>}
    </button>
  );
}

function ChatRow({ id, title, updated, active, running }: { id: number; title: string; updated: number; active: boolean; running: boolean }) {
  const { act, setView } = useUI();
  const [mode, setMode] = useState<"idle" | "menu" | "rename" | "delete">("idle");
  const [name, setName] = useState(title);
  if (mode === "rename") {
    return (
      <form
        className="px-1 py-0.5"
        onSubmit={(e) => {
          e.preventDefault();
          void act("rename_chat", { id, title: name }).then(() => setMode("idle"));
        }}
      >
        <input
          autoFocus
          value={name}
          onChange={(e) => setName(e.target.value)}
          onKeyDown={(e) => e.key === "Escape" && setMode("idle")}
          onBlur={() => setMode("idle")}
          aria-label="Chat name"
          className="h-8 w-full rounded-lg border border-line-2 bg-bg px-2.5 text-[13px] outline-none focus:border-text-3"
        />
      </form>
    );
  }
  if (mode === "delete") {
    return (
      <div className="flex h-9 items-center gap-2 rounded-lg bg-sel px-2.5 text-[12.5px]">
        <span className="flex-1 truncate">Delete this chat?</span>
        <button type="button" className="font-medium text-bad" onClick={() => void act("delete_chat", { id }).then(() => setMode("idle"))}>
          Delete
        </button>
        <button type="button" className="text-text-2" onClick={() => setMode("idle")}>
          Keep
        </button>
      </div>
    );
  }
  return (
    <div className={cx("group relative flex h-[34px] items-center rounded-lg transition-colors", active ? "bg-sel" : "hover:bg-hover")}>
      <button
        type="button"
        onClick={() => {
          void act("select_chat", { id });
          setView("chat");
        }}
        className={cx("flex h-full min-w-0 flex-1 items-center gap-2 pl-2.5 text-left", active ? "text-text" : "text-text-2")}
      >
        {running && <span className="h-1.5 w-1.5 flex-none animate-pulse rounded-full bg-text" aria-label="Answering" />}
        <span className="min-w-0 flex-1 truncate">{title || "New chat"}</span>
      </button>
      <span className={cx("flex-none pl-2 pr-2.5 font-mono text-[11px] text-text-3", "group-hover:hidden", mode === "menu" && "hidden")}>{ago(updated)}</span>
      <button
        type="button"
        aria-label="Chat actions"
        onClick={() => setMode(mode === "menu" ? "idle" : "menu")}
        className={cx("mr-1 hidden h-7 w-7 place-items-center rounded-md text-text-2 hover:bg-sel hover:text-text group-hover:grid", mode === "menu" && "grid")}
      >
        <MoreHorizontal size={15} />
      </button>
      {mode === "menu" && (
        <div className="rise absolute right-1 top-[calc(100%+4px)] z-30 w-36 rounded-xl border border-line-2 bg-bg p-1 shadow-[0_18px_50px_-20px_rgba(0,0,0,0.5)]" onMouseLeave={() => setMode("idle")}>
          <button type="button" className="w-full rounded-lg px-2.5 py-1.5 text-left hover:bg-hover" onClick={() => { setName(title); setMode("rename"); }}>
            Rename
          </button>
          <button type="button" disabled={running} className="w-full rounded-lg px-2.5 py-1.5 text-left text-bad hover:bg-hover disabled:opacity-40" onClick={() => setMode("delete")}>
            Delete
          </button>
        </div>
      )}
    </div>
  );
}

export function Sidebar() {
  const { snap, view, act, setView, setPalette, scanning, proofStage, download, engine: engineProgress } = useUI();
  if (!snap) return null;
  const { saved, platform, machine, running } = snap;
  // One honest line for whatever is actually in flight; click jumps to the view that owns it.
  const pct = (p: { bytes: number; total: number } | null) => (p && p.total > 0 ? ` · ${Math.round((p.bytes / p.total) * 100)}%` : "…");
  const activity: { label: string; view: View } | null =
    running.chat_session !== null
      ? { label: "Answering…", view: "chat" }
      : running.proof
        ? { label: proofStage ?? "Running Proof…", view: "proof" }
        : scanning
          ? { label: "Scanning this PC…", view: "pc" }
          : running.download
            ? { label: `Downloading model${pct(download)}`, view: "models" }
            : running.engine_install
              ? { label: `Installing llama.cpp${pct(engineProgress)}`, view: "settings" }
              : null;
  const active = saved.sessions[saved.active];
  const chats = [...saved.sessions].sort((a, b) => b.updated - a.updated);
  const icon = { size: 16, strokeWidth: 1.75 };
  return (
    <aside className={cx("flex w-[248px] flex-none flex-col border-r border-line bg-side px-2.5 pb-2", platform === "macos" ? "pt-9" : "pt-3")}>
      <div data-tauri-drag-region className="flex h-9 items-center gap-2.5 px-2.5 pb-2 font-semibold tracking-[-0.02em]">
        <Logo />
        <span data-tauri-drag-region className="flex-1">Rend</span>
      </div>
      <nav className="flex flex-col gap-0.5" aria-label="Main">
        <NavRow
          primary
          icon={<SquarePen {...icon} />}
          label="New chat"
          keys={shortcut("N", platform)}
          onClick={() => {
            void act("new_chat");
            setView("chat");
          }}
        />
        <NavRow icon={<Search {...icon} />} label="Search" keys={shortcut("K", platform)} onClick={() => setPalette(true)} />
        <NavRow icon={<GaugeIcon {...icon} />} label="Proof" view="proof" />
        <NavRow icon={<Box {...icon} />} label="Models" view="models" />
        <NavRow icon={<Zap {...icon} />} label="Launch an app" view="launch" />
      </nav>
      <div className="px-2.5 pb-1.5 pt-5 text-[11.5px] text-text-3">Chats</div>
      <div className="-mx-1 flex min-h-0 flex-1 flex-col gap-0.5 overflow-y-auto px-1">
        {chats.length === 0 && <div className="px-2.5 py-1 text-text-3">No chats yet</div>}
        {chats.map((chat) => (
          <ChatRow key={chat.id} id={chat.id} title={chat.title} updated={chat.updated} active={chat.id === active?.id && view === "chat"} running={running.chat_session === chat.id} />
        ))}
      </div>
      <div className="-mx-2.5 mt-2 border-t border-line px-2.5 pt-2">
        {activity && (
          <button
            type="button"
            onClick={() => setView(activity.view)}
            className="mb-1 flex h-7 w-full items-center gap-2 rounded-lg px-2 text-left text-[12px] text-text-2 transition-colors hover:bg-hover hover:text-text"
          >
            <span aria-hidden className="h-1.5 w-1.5 flex-none animate-pulse rounded-full bg-text" />
            <span className="min-w-0 flex-1 truncate">{activity.label}</span>
          </button>
        )}
        <div className="flex items-center gap-1.5 text-[12.5px] text-text-2">
          <button
            type="button"
            aria-current={view === "pc" ? "page" : undefined}
            onClick={() => setView("pc")}
            title={`${machine.os} · ${machine.cores} cores`}
            className={cx("flex h-8 min-w-0 flex-1 items-center gap-2.5 rounded-lg px-2.5 text-left transition-colors hover:bg-hover hover:text-text", view === "pc" && "bg-sel text-text")}
          >
            <Cpu size={14} strokeWidth={1.75} className="flex-none" />
            <span className="min-w-0 flex-1 truncate">This PC{machine.ram_bytes ? ` · ${Math.round(machine.ram_bytes / 1e9)} GB` : ""}</span>
          </button>
          <button type="button" aria-label="Settings" title={`Settings (${shortcut(",", platform)})`} onClick={() => setView("settings")} className="grid h-8 w-8 place-items-center rounded-lg hover:bg-hover hover:text-text">
            <Settings2 size={15} strokeWidth={1.75} />
          </button>
        </div>
      </div>
    </aside>
  );
}

export function Toasts() {
  const toasts = useUI((s) => s.toasts);
  return (
    <div aria-live="polite" className="pointer-events-none fixed inset-x-0 bottom-6 z-50 flex flex-col items-center gap-2">
      {toasts.map((t) => (
        <div key={t.id} className={cx("rise pointer-events-auto max-w-[560px] rounded-xl border px-4 py-2.5 text-[13px] shadow-[0_18px_50px_-20px_rgba(0,0,0,0.5)]", t.tone === "error" ? "border-bad/40 bg-bg text-text" : "border-line-2 bg-invert text-on-invert")}>
          {t.tone === "error" && <span className="mr-2 inline-block h-1.5 w-1.5 -translate-y-0.5 rounded-full bg-bad" />}
          {t.text}
        </div>
      ))}
    </div>
  );
}
