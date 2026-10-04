import { Box, Cpu, Download, Gauge, MessageSquare, Moon, Search, Settings2, SquarePen, Zap } from "lucide-react";
import { useEffect, useMemo, useState, type ReactNode } from "react";
import { ago } from "../format";
import { useUI } from "../store";
import { cx, Kbd } from "./ui";

interface Item {
  id: string;
  group: "Actions" | "Chats";
  label: string;
  icon: ReactNode;
  hint?: string;
  run: () => void;
}

/** Ctrl/⌘ K: jump to chats, screens and common actions. */
export function Palette() {
  const { snap, palette, setPalette, setView, act, scanPC } = useUI();
  const [query, setQuery] = useState("");
  const [index, setIndex] = useState(0);

  const items = useMemo<Item[]>(() => {
    if (!snap) return [];
    const s = snap.saved;
    const go = (fn: () => void) => () => {
      setPalette(false);
      fn();
    };
    const icon = { size: 15, strokeWidth: 1.75 };
    const canProve = !!snap.model?.runs_in_rend && !snap.running.proof;
    const actions: Item[] = [
      { id: "new", group: "Actions", label: "New chat", icon: <SquarePen {...icon} />, run: go(() => { void act("new_chat"); setView("chat"); }) },
      ...(!snap.model ? [{ id: "dl-model", group: "Actions" as const, label: "Download the starter model", icon: <Download {...icon} />, run: go(() => { setView("models"); void act("download_model"); }) }] : []),
      ...(canProve ? [{ id: "proof-run", group: "Actions" as const, label: `Run Proof at ${s.proof_limit_mib} MiB`, icon: <Gauge {...icon} />, run: go(() => { setView("proof"); void act("run_proof"); }) }] : []),
      { id: "proof", group: "Actions", label: "Open Proof", icon: <Gauge {...icon} />, run: go(() => setView("proof")) },
      { id: "models", group: "Actions", label: "Open Models", icon: <Box {...icon} />, run: go(() => setView("models")) },
      { id: "launch", group: "Actions", label: "Launch an app", icon: <Zap {...icon} />, run: go(() => setView("launch")) },
      { id: "pc", group: "Actions", label: "Open This PC", icon: <Cpu {...icon} />, run: go(() => setView("pc")) },
      { id: "scan", group: "Actions", label: "Scan this PC", icon: <Cpu {...icon} />, run: go(() => { setView("pc"); void scanPC(); }) },
      {
        id: "engine",
        group: "Actions",
        label: s.engine === "rend" ? "Switch to llama.cpp" : "Switch to the Rend engine",
        icon: <Cpu {...icon} />,
        run: go(() => void act("update_settings", { patch: { engine: s.engine === "rend" ? "external" : "rend" } })),
      },
      ...(!snap.engine.external && snap.engine.can_install
        ? [{ id: "install-engine", group: "Actions" as const, label: "Install llama.cpp · 19 MB", icon: <Download {...icon} />, run: go(() => { setView("settings"); void act("install_engine"); }) }]
        : []),
      {
        id: "theme",
        group: "Actions",
        label: document.documentElement.classList.contains("dark") ? "Use light theme" : "Use dark theme",
        icon: <Moon {...icon} />,
        run: go(() => void act("update_settings", { patch: { theme: document.documentElement.classList.contains("dark") ? "light" : "dark" } })),
      },
      { id: "settings", group: "Actions", label: "Settings", icon: <Settings2 {...icon} />, run: go(() => setView("settings")) },
    ];
    const chats: Item[] = [...s.sessions]
      .sort((a, b) => b.updated - a.updated)
      .map((chat) => ({
        id: `chat-${chat.id}`,
        group: "Chats",
        label: chat.title || "New chat",
        hint: ago(chat.updated),
        icon: <MessageSquare {...icon} />,
        run: go(() => { void act("select_chat", { id: chat.id }); setView("chat"); }),
      }));
    return [...actions, ...chats];
  }, [snap, act, setPalette, setView, scanPC]);

  const shown = items.filter((item) => item.label.toLowerCase().includes(query.toLowerCase()));

  useEffect(() => {
    if (palette) {
      setQuery("");
      setIndex(0);
    }
  }, [palette]);
  useEffect(() => setIndex(0), [query]);

  if (!palette) return null;
  let group = "";
  return (
    <div className="fixed inset-0 z-40 flex justify-center bg-scrim pt-[14vh] backdrop-blur-[2px]" onMouseDown={() => setPalette(false)}>
      <div role="dialog" aria-label="Command palette" className="rise h-fit w-[560px] overflow-hidden rounded-[14px] border border-line-2 bg-bg shadow-[0_30px_80px_-30px_rgba(0,0,0,0.55)]" onMouseDown={(e) => e.stopPropagation()}>
        <div className="flex h-[52px] items-center gap-2.5 border-b border-line px-[18px]">
          <Search size={16} className="text-text-3" />
          <input
            autoFocus
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search chats and actions"
            aria-label="Search chats and actions"
            className="flex-1 bg-transparent text-[15px] outline-none placeholder:text-text-3"
            onKeyDown={(e) => {
              if (e.key === "Escape") setPalette(false);
              else if (e.key === "ArrowDown") { e.preventDefault(); setIndex((i) => Math.min(shown.length - 1, i + 1)); }
              else if (e.key === "ArrowUp") { e.preventDefault(); setIndex((i) => Math.max(0, i - 1)); }
              else if (e.key === "Enter") shown[index]?.run();
            }}
          />
          <Kbd>Esc</Kbd>
        </div>
        <div className="max-h-[380px] overflow-y-auto py-1.5" role="listbox">
          {shown.length === 0 && <div className="px-[18px] py-3 text-text-3">Nothing matches.</div>}
          {shown.map((item, i) => {
            const header = item.group !== group ? (group = item.group) : null;
            return (
              <div key={item.id}>
                {header && <div className="px-[18px] pb-1 pt-2.5 text-[11.5px] text-text-3">{header}</div>}
                <button
                  type="button"
                  role="option"
                  aria-selected={i === index}
                  onMouseEnter={() => setIndex(i)}
                  onClick={item.run}
                  className={cx("flex h-[38px] w-full items-center gap-3 px-[18px] text-left", i === index ? "bg-sel text-text" : "text-text-2")}
                >
                  {item.icon}
                  <span className="min-w-0 flex-1 truncate">{item.label}</span>
                  {item.hint ? <Kbd>{item.hint}</Kbd> : i === index && <Kbd>Enter</Kbd>}
                </button>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
