// One door to the backend. Inside the app it calls Tauri commands; in a plain
// browser (`npm run dev`) it uses the mock in mock.ts so the UI can be
// previewed and screenshotted without a model.

import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { open, save } from "@tauri-apps/plugin-dialog";
import { mock } from "./mock";

export const inTauri = typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;

export function call<T>(command: string, args?: Record<string, unknown>): Promise<T> {
  return inTauri ? invoke<T>(command, args) : mock.call<T>(command, args);
}

export function on<T>(event: string, handler: (payload: T) => void): () => void {
  if (!inTauri) return mock.on<T>(event, handler);
  let stop: (() => void) | undefined;
  let cancelled = false;
  listen<T>(event, (e) => handler(e.payload)).then((unlisten) => {
    if (cancelled) unlisten();
    else stop = unlisten;
  });
  return () => {
    cancelled = true;
    stop?.();
  };
}

export async function pickFile(title: string, filters?: { name: string; extensions: string[] }[], directory?: string): Promise<string | null> {
  if (!inTauri) return null;
  const chosen = await open({ title, filters, defaultPath: directory, multiple: false, directory: false });
  return typeof chosen === "string" ? chosen : null;
}

export async function pickFolder(title: string): Promise<string | null> {
  if (!inTauri) return null;
  const chosen = await open({ title, directory: true, multiple: false });
  return typeof chosen === "string" ? chosen : null;
}

export async function saveFile(title: string, defaultPath: string): Promise<string | null> {
  if (!inTauri) return null;
  return save({ title, defaultPath, filters: [{ name: "JSON report", extensions: ["json"] }] });
}

export const windowControls = {
  minimize: () => inTauri && getCurrentWindow().minimize(),
  toggleMaximize: () => inTauri && getCurrentWindow().toggleMaximize(),
  close: () => inTauri && getCurrentWindow().close(),
  /** Reports whether the window is maximized, now and after every resize. */
  watchMaximized(change: (maximized: boolean) => void): () => void {
    if (!inTauri) return () => undefined;
    const win = getCurrentWindow();
    const check = () => void win.isMaximized().then(change);
    check();
    const stop = win.onResized(check);
    return () => void stop.then((unlisten) => unlisten());
  },
};
