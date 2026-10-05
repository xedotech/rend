import { ArrowUp } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { call } from "../api";
import { useUI } from "../store";
import type { Library } from "../types";
import { cx, Menu } from "./ui";

const LIMITS = [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096];
/** What the cap buys: it bounds Rend-owned bytes (KV + working space),
 *  so bigger means longer chats on bigger models — the weights still
 *  stream from disk either way. */
const limitHint = (mib: number) =>
  mib <= 16
    ? "Tight on purpose — watch it fit"
    : mib <= 128
      ? "Enough for the 0.5B and short chats"
      : mib <= 512
        ? "Room for bigger models"
        : "Long chats on the biggest models";

export function Composer({ placeholder, autoFocus }: { placeholder: string; autoFocus?: boolean }) {
  const { snap, draft, setDraft, act, setView } = useUI();
  const [library, setLibrary] = useState<Library | null>(null);
  const area = useRef<HTMLTextAreaElement>(null);
  const modelsDir = snap?.saved.models_dir;

  useEffect(() => {
    void call<Library>("library").then(setLibrary).catch(() => setLibrary(null));
  }, [modelsDir, snap?.saved.model]);

  useEffect(() => {
    const el = area.current;
    if (!el) return;
    el.style.height = "0px";
    el.style.height = `${Math.min(200, el.scrollHeight)}px`;
    el.style.overflowY = el.scrollHeight > 200 ? "auto" : "hidden";
  }, [draft]);

  useEffect(() => {
    if (autoFocus) area.current?.focus();
  }, [autoFocus]);

  if (!snap) return null;
  const { saved, running, model } = snap;
  const active = saved.sessions[saved.active];
  const busy = running.chat_session !== null;
  const answeringHere = busy && running.chat_session === active?.id;
  const canSend = draft.trim().length > 0 && !busy && !!model?.is_model;

  const send = async () => {
    if (!canSend) return;
    const text = draft;
    setDraft("");
    const ok = await act("send", { text });
    if (!ok) setDraft(text);
  };

  const models = (library?.files ?? []).filter((m) => m.is_model);
  return (
    <div className="flex flex-col gap-3 rounded-[22px] border border-line-2 bg-composer px-[18px] pb-2.5 pt-3.5 shadow-[0_1px_0_var(--line),0_14px_36px_-26px_rgba(0,0,0,0.45)] transition-colors focus-within:border-text-3">
      <textarea
        ref={area}
        rows={1}
        value={draft}
        aria-label="Message"
        placeholder={placeholder}
        onChange={(e) => setDraft(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault();
            void send();
          }
        }}
        className="selectable max-h-[200px] min-h-[22px] w-full resize-none bg-transparent text-[14.5px] leading-[1.55] text-text outline-none placeholder:text-text-3"
      />
      <div className="-ml-2 flex items-center gap-1">
        <Menu
          mono
          label={model ? model.name.replace(/\.gguf$/i, "") : "Choose a model"}
          value={saved.model}
          disabled={busy}
          options={models.map((m) => ({ value: m.path, text: m.name.replace(/\.gguf$/i, ""), hint: m.describe + (m.runs_in_rend ? "" : " · llama.cpp only") }))}
          onSelect={(path) => void act("use_model", { path })}
          footer={{ text: "Manage models…", onClick: () => setView("models") }}
        />
        <Menu
          label={saved.engine === "rend" ? "Rend engine" : "llama.cpp"}
          value={saved.engine}
          disabled={busy}
          options={[
            { value: "rend", text: "Rend engine", hint: model && !model.runs_in_rend ? "Needs a Qwen2/Qwen3 model" : "Built in · runs inside a memory limit · slower" },
            { value: "external", text: "llama.cpp", hint: snap.engine.external ? (snap.platform === "windows" ? (saved.engine_limit_mib > 0 ? `Faster · limited to ${saved.engine_limit_mib} MiB` : "Faster · memory measured") : "Faster · memory not limited by Rend") : "Not set up yet" },
          ]}
          onSelect={(engine) => void act("update_settings", { patch: { engine } })}
        />
        {saved.engine === "rend" && (
          <Menu
            mono
            label={`${saved.chat_limit_mib} MiB`}
            value={saved.chat_limit_mib}
            disabled={busy}
            options={LIMITS.map((mib) => ({ value: mib, text: `${mib} MiB`, hint: limitHint(mib) }))}
            onSelect={(mib) => void act("update_settings", { patch: { chat_limit_mib: mib } })}
          />
        )}
        <div className="flex-1" />
        {answeringHere ? (
          <button type="button" aria-label="Stop answer" title="Stop (Esc)" onClick={() => void call("stop")} className="grid h-8 w-8 place-items-center rounded-full bg-invert transition-opacity hover:opacity-85">
            <span className="h-2.5 w-2.5 rounded-[2px] bg-on-invert" />
          </button>
        ) : (
          <button
            type="button"
            aria-label="Send"
            disabled={!canSend}
            onClick={() => void send()}
            className={cx("grid h-8 w-8 place-items-center rounded-full transition-colors", canSend ? "bg-invert text-on-invert hover:opacity-85" : "bg-line-2 text-text-3")}
          >
            <ArrowUp size={16} strokeWidth={2.25} />
          </button>
        )}
      </div>
    </div>
  );
}
