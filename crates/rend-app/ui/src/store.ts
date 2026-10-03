import { create } from "zustand";
import { call, on } from "./api";
import type { ChatPush, Memory, Progress, ProofPush, Snapshot, View } from "./types";

export interface Stream {
  session: number;
  text: string;
  tokens: number;
  read: number;
  total: number;
}

interface Toast {
  id: number;
  text: string;
  tone: "info" | "error";
}

interface UI {
  snap: Snapshot | null;
  view: View;
  stream: Stream | null;
  memory: Memory | null;
  proofStage: string | null;
  download: { bytes: number; total: number } | null;
  engine: { bytes: number; total: number } | null;
  toasts: Toast[];
  palette: boolean;
  draft: string;
  setView: (view: View) => void;
  setPalette: (open: boolean) => void;
  setDraft: (draft: string) => void;
  toast: (text: string, tone?: Toast["tone"]) => void;
  refresh: () => Promise<void>;
  /** Calls a command that returns a fresh snapshot; errors become toasts. */
  act: (command: string, args?: Record<string, unknown>) => Promise<boolean>;
}

export const useUI = create<UI>((set, get) => ({
  snap: null,
  view: "chat",
  stream: null,
  memory: null,
  proofStage: null,
  download: null,
  engine: null,
  toasts: [],
  palette: false,
  draft: "",
  setView: (view) => set({ view, palette: false }),
  setPalette: (palette) => set({ palette }),
  setDraft: (draft) => set({ draft }),
  toast: (text, tone = "info") => {
    const id = Date.now() + Math.random();
    set({ toasts: [...get().toasts, { id, text, tone }] });
    setTimeout(() => set({ toasts: get().toasts.filter((t) => t.id !== id) }), tone === "error" ? 6000 : 3500);
  },
  refresh: async () => {
    const snap = await call<Snapshot>("snapshot");
    set({ snap });
  },
  act: async (command, args) => {
    try {
      const snap = await call<Snapshot>(command, args);
      if (snap && typeof snap === "object" && "saved" in snap) set({ snap });
      return true;
    } catch (error) {
      get().toast(String(error), "error");
      return false;
    }
  },
}));

/** Wires backend events into the store. Call once at startup. */
export function connect(): () => void {
  const { getState: get, setState: set } = useUI;
  const stops = [
    on<null>("state", () => void get().refresh()),
    on<ChatPush>("chat", (push) => {
      const current = get().stream;
      switch (push.type) {
        case "prompt":
          set({ stream: { session: push.session, text: current?.session === push.session ? current.text : "", tokens: 0, read: push.read, total: push.total } });
          break;
        case "text": {
          const base = current?.session === push.session ? current : { session: push.session, text: "", tokens: 0, read: 0, total: 0 };
          set({ stream: { ...base, text: base.text + push.text, tokens: push.tokens } });
          break;
        }
        case "memory":
          set({ memory: push.memory });
          break;
        case "done":
          set({ stream: null });
          void get().refresh();
          break;
      }
    }),
    on<ProofPush>("proof", (push) => {
      if (push.type === "stage") set({ proofStage: push.text });
      else {
        set({ proofStage: null });
        void get().refresh();
      }
    }),
    on<Progress>("download", (p) => {
      if (p.type === "progress") set({ download: { bytes: p.bytes, total: p.total } });
      else {
        set({ download: null });
        get().toast(p.message, p.ok ? "info" : "error");
      }
    }),
    on<Progress>("engine", (p) => {
      if (p.type === "progress") set({ engine: { bytes: p.bytes, total: p.total } });
      else {
        set({ engine: null });
        get().toast(p.message, p.ok ? "info" : "error");
      }
    }),
  ];
  return () => stops.forEach((stop) => stop());
}
