import { useEffect } from "react";
import { call } from "./api";
import { Sidebar, Toasts } from "./components/chrome";
import { Palette } from "./components/Palette";
import { connect, useUI } from "./store";
import { ChatView } from "./views/Chat";
import { LaunchView } from "./views/Launch";
import { ModelsView } from "./views/Models";
import { ProofView } from "./views/Proof";
import { SettingsView } from "./views/Settings";
import { ThisPCView } from "./views/ThisPC";

function useTheme() {
  const theme = useUI((s) => s.snap?.saved.theme ?? "system");
  useEffect(() => {
    const media = window.matchMedia("(prefers-color-scheme: dark)");
    const apply = () => document.documentElement.classList.toggle("dark", theme === "dark" || (theme === "system" && media.matches));
    apply();
    media.addEventListener("change", apply);
    return () => media.removeEventListener("change", apply);
  }, [theme]);
}

function useShortcuts() {
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      const { setPalette, palette, setView, act, snap } = useUI.getState();
      const mod = e.ctrlKey || e.metaKey;
      if (mod && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPalette(!palette);
      } else if (mod && e.key.toLowerCase() === "n") {
        e.preventDefault();
        void act("new_chat");
        setView("chat");
      } else if (mod && e.key === ",") {
        e.preventDefault();
        setView("settings");
      } else if (e.key === "Escape" && !palette && snap !== null && snap.running.chat_session !== null) {
        // Escape inside a text field means "cancel this edit" — a rename
        // or the composer — not "stop the answer".
        const el = e.target as HTMLElement | null;
        if (el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.isContentEditable)) return;
        void call("stop");
      }
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, []);
}

export function App() {
  const { snap, view, refresh } = useUI();
  useTheme();
  useShortcuts();
  useEffect(() => {
    const stop = connect();
    void refresh();
    return stop;
  }, [refresh]);
  if (!snap) return <div className="h-full bg-bg" />;
  return (
    <div className="flex h-full bg-bg text-text">
      <Sidebar />
      <main className="flex min-w-0 flex-1 flex-col">
        {view === "chat" && <ChatView />}
        {view === "proof" && <ProofView />}
        {view === "models" && <ModelsView />}
        {view === "launch" && <LaunchView />}
        {view === "settings" && <SettingsView />}
        {view === "pc" && <ThisPCView />}
      </main>
      <Palette />
      <Toasts />
    </div>
  );
}
