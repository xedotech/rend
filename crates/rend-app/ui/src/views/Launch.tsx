import { useState } from "react";
import { call, pickFile } from "../api";
import { TopBar } from "../components/chrome";
import { Button, PageHeader, SectionLabel, Toggle } from "../components/ui";
import { fileName } from "../format";
import { useUI } from "../store";

function PathRow({ label, value, placeholder, onPick }: { label: string; value: string; placeholder: string; onPick: () => void }) {
  return (
    <div className="grid grid-cols-[140px_minmax(0,1fr)_auto] items-center gap-4 border-b border-line py-3.5">
      <span className="text-text-2">{label}</span>
      <span className={value ? "selectable truncate font-mono text-[12.5px]" : "text-text-3"} title={value}>
        {value || placeholder}
      </span>
      <Button size="sm" onClick={onPick}>
        Choose…
      </Button>
    </div>
  );
}

const MEASURED: [string, string, string][] = [
  ["Video encode on the CPU (ffmpeg), Linux test machine", "0.993×", "No gain"],
  ["Reading one large file, Linux test machine", "1.013×", "No reliable gain"],
  ["Reading a 412 MiB file after cache eviction, Windows test PC", "0.7–1.2×", "No reliable gain"],
  ["Higher priority while busy loops saturated the CPU, Windows test PC", "2.3–3.5×", "Faster under load"],
  ["Your apps and files", "–", "Not measured"],
];

const osName = (s: { machine: { os: string }; platform: string }) => (s.platform === "macos" ? "macOS" : s.machine.os);

export function LaunchView() {
  const { snap, act, toast } = useUI();
  const [status, setStatus] = useState<string | null>(null);
  if (!snap) return null;
  const s = snap.saved;
  const linux = snap.platform === "linux";
  const windows = snap.platform === "windows";
  const readAhead = linux || windows;
  const preview = s.genperf_program ? `${fileName(s.genperf_program)}${s.genperf_file ? ` "${s.genperf_file}"` : ""}` : "";
  return (
    <>
      <TopBar border={false} />
      <div className="flex min-h-0 flex-1 flex-col gap-7 overflow-y-auto px-8 pb-8">
        <PageHeader title="Launch an app" />
        <p className="-mt-4 max-w-[70ch] text-[13px] text-text-2">
          Open an app and its file through Rend. Rend can read the file into the OS cache first, and on Windows ask for a bigger CPU share. These help only when the app is waiting on the disk or the processor.
        </p>
        <section className="max-w-[860px] border-t border-line">
          <PathRow
            label="App"
            value={s.genperf_program}
            placeholder="No app chosen"
            onPick={async () => {
              const path = await pickFile("Choose the app to open", snap.platform === "windows" ? [{ name: "Programs", extensions: ["exe"] }] : undefined);
              if (path) void act("update_settings", { patch: { genperf_program: path } });
            }}
          />
          <PathRow
            label="File"
            value={s.genperf_file}
            placeholder="Optional: the project, photo or video it opens"
            onPick={async () => {
              const path = await pickFile("Choose the file it opens");
              if (path) void act("update_settings", { patch: { genperf_file: path } });
            }}
          />
          <div className="grid grid-cols-[140px_minmax(0,1fr)_auto] items-center gap-4 border-b border-line py-3.5">
            <span className="text-text-2">Read ahead</span>
            <span className="text-[12.5px] text-text-3">
              {readAhead
                ? "Reads the file into the OS cache first. Helps only when the app waits on the disk."
                : `Not available on ${osName(snap)} yet — the app still opens with your file.`}
            </span>
            <Toggle label="Read the file ahead of time" on={readAhead && s.genperf_prefetch} disabled={!readAhead} onChange={(v) => void act("update_settings", { patch: { genperf_prefetch: v } })} />
          </div>
          <div className="grid grid-cols-[140px_minmax(0,1fr)_auto] items-center gap-4 border-b border-line py-3.5">
            <span className="text-text-2">Higher priority</span>
            <span className="text-[12.5px] text-text-3">
              {windows
                ? "Asks Windows for more CPU share. Helps only under load; ends when the app exits."
                : `Windows only — the app still opens normally on ${osName(snap)}.`}
            </span>
            <Toggle label="Higher priority" on={windows && s.genperf_priority} disabled={!windows} onChange={(v) => void act("update_settings", { patch: { genperf_priority: v } })} />
          </div>
          {preview && (
            <div className="grid grid-cols-[140px_minmax(0,1fr)] items-center gap-4 border-b border-line py-3.5">
              <span className="text-text-2">Will run</span>
              <span className="selectable truncate font-mono text-[12.5px]">{preview}</span>
            </div>
          )}
          <div className="flex items-center gap-3 pt-4">
            <Button
              variant="solid"
              disabled={!s.genperf_program}
              onClick={async () => {
                try {
                  setStatus(await call<string>("launch_app"));
                } catch (e) {
                  toast(String(e), "error");
                }
              }}
            >
              Launch
            </Button>
            {status ? (
              <span className="text-[13px] text-text-2">{status}</span>
            ) : (
              !s.genperf_program && <span className="text-[13px] text-text-3">Choose an app above — Launch stays off until then.</span>
            )}
          </div>
        </section>
        <section className="max-w-[860px]">
          <SectionLabel>Measured so far</SectionLabel>
          <div className="border-t border-line">
            {MEASURED.map(([test, ratio, result]) => (
              <div key={test} className="grid grid-cols-[minmax(0,1fr)_90px_150px] items-center gap-4 border-b border-line py-3 text-[13px]">
                <span className="text-text-2">{test}</span>
                <span className="font-mono text-[12.5px]">{ratio}</span>
                <span className="text-text-3">{result}</span>
              </div>
            ))}
          </div>
          <p className="mt-3 text-[12px] text-text-3">A gain counts only when it's larger than run-to-run variation. Measure your own task before relying on this.</p>
        </section>
      </div>
    </>
  );
}
