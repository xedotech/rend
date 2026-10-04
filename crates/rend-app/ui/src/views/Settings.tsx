import { useState, type ReactNode } from "react";
import { call, pickFile, pickFolder } from "../api";
import { TopBar } from "../components/chrome";
import { Button, cx, Pill, Seg, Toggle } from "../components/ui";
import { bytes, fileName } from "../format";
import { useUI } from "../store";

type Section = "general" | "chat" | "engines" | "boost" | "license" | "folders";
const SECTIONS: [Section, string][] = [
  ["general", "General"],
  ["chat", "Chat"],
  ["engines", "Engines"],
  ["boost", "Silent Boost"],
  ["license", "License"],
  ["folders", "Folders"],
];

function Row({ title, help, children }: { title: string; help?: ReactNode; children: ReactNode }) {
  return (
    <div className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-6 border-b border-line py-4">
      <div className="min-w-0">
        <div>{title}</div>
        {help && <div className="mt-0.5 text-[12.5px] text-text-3">{help}</div>}
      </div>
      <div className="flex items-center gap-2">{children}</div>
    </div>
  );
}

export function SettingsView() {
  const { snap, act, engine: engineProgress, toast } = useUI();
  const [section, setSection] = useState<Section>("general");
  // What the toggle was last set to here; the snapshot's daemon check is
  // the truth whenever the view opens or nothing was requested yet.
  const [asked, setAsked] = useState<boolean | null>(null);
  if (!snap) return null;
  const boost = asked ?? snap.boost_running;
  const s = snap.saved;
  const patch = (p: Record<string, unknown>) => void act("update_settings", { patch: p });
  // Where the llama.cpp binary came from, in plain words.
  const engineSource =
    snap.engine.source === "bundled" ? "downloaded by Rend" : snap.engine.source === "env" ? "from REND_LLAMA_CLI" : snap.engine.source === "chosen" ? "a file you chose" : null;
  return (
    <>
      <TopBar border={false} />
      <div className="flex min-h-0 flex-1">
        <nav className="flex w-[200px] flex-none flex-col gap-0.5 border-r border-line px-3.5 pt-2" aria-label="Settings sections">
          <h1 className="px-2.5 pb-3 text-[20px] font-semibold tracking-[-0.03em]">Settings</h1>
          {SECTIONS.map(([id, label]) => (
            <button key={id} type="button" aria-current={section === id} onClick={() => setSection(id)} className={cx("h-8 rounded-lg px-2.5 text-left transition-colors", section === id ? "bg-sel text-text" : "text-text-2 hover:bg-hover hover:text-text")}>
              {label}
            </button>
          ))}
        </nav>
        <div className="min-w-0 flex-1 overflow-y-auto px-10 pb-10 pt-2">
          <div className="max-w-[760px]">
            <h2 className="pb-2 text-[17px] font-semibold tracking-[-0.02em]">{SECTIONS.find(([id]) => id === section)?.[1]}</h2>
            {section === "general" && (
              <>
                <Row title="Theme">
                  <Seg label="Theme" value={s.theme} options={[["system", "System"], ["light", "Light"], ["dark", "Dark"]]} onChange={(theme) => patch({ theme })} />
                </Row>
                <Row title="Setup guide" help="Shows the four setup steps again on a new chat.">
                  <Button size="sm" onClick={() => void act("reset_setup")}>Restart</Button>
                </Row>
                <Row title="Version" help={`${snap.machine.os} · ${snap.machine.cores} cores${snap.machine.ram_bytes ? ` · ${bytes(snap.machine.ram_bytes)}` : ""}`}>
                  <span className="font-mono text-[12px] text-text-3">Rend {snap.version} preview</span>
                </Row>
              </>
            )}
            {section === "chat" && (
              <>
                <Row title="Answer length" help="The most tokens an answer may use.">
                  <Seg mono label="Answer length" value={s.answer_tokens} options={[[128, "128"], [256, "256"], [512, "512"]]} onChange={(answer_tokens) => patch({ answer_tokens })} />
                </Row>
                <Row title="Creativity" help="llama.cpp only. The Rend engine always picks the most likely word.">
                  <input type="range" min={0} max={1.5} step={0.1} value={s.temperature} aria-label="Creativity" onChange={(e) => patch({ temperature: Number(e.target.value) })} className="w-40" />
                  <span className="w-8 text-right font-mono text-[12px]">{s.temperature.toFixed(1)}</span>
                </Row>
                <Row title="llama.cpp memory" help="A shorter context uses less memory.">
                  <Seg label="llama.cpp memory" value={s.less_memory} options={[[true, "Less memory"], [false, "Balanced"]]} onChange={(less_memory) => patch({ less_memory })} />
                </Row>
                <Row title="Chat memory window" help="llama.cpp only. How much of the conversation it can see at once — bigger remembers more history and uses more RAM. 32k on a 4B model alone needs ~5 GB of RAM.">
                  <Seg
                    mono
                    label="Chat memory window"
                    value={s.chat_ctx || (s.less_memory ? 2048 : 4096)}
                    options={[[2048, "2,048"], [4096, "4,096"], [8192, "8,192"], [16384, "16,384"], [32768, "32,768"]]}
                    onChange={(chat_ctx) => patch({ chat_ctx })}
                  />
                </Row>
                <Row
                  title="llama.cpp memory limit"
                  help={
                    snap.platform === "windows"
                      ? "External engine only, in MiB. Off by default — its peak memory is measured and shown after each answer either way. A limit makes Windows refuse the engine more than this."
                      : "Windows only, and only for the external engine. The measured peak still shows after each answer."
                  }
                >
                  <Seg
                    mono
                    label="llama.cpp memory limit"
                    value={s.engine_limit_mib}
                    options={[[0, "Off"], [512, "512"], [1024, "1,024"], [2048, "2,048"], [4096, "4,096"], [8192, "8,192"]]}
                    onChange={(engine_limit_mib) => patch({ engine_limit_mib })}
                    disabled={snap.platform !== "windows"}
                  />
                </Row>
              </>
            )}
            {section === "engines" && (
              <>
                <Row title="Rend engine" help="Built in. Runs Qwen2 models inside a memory limit. A few seconds per token.">
                  {s.engine === "rend" ? (
                    <Pill tone="ok">Active</Pill>
                  ) : (
                    <>
                      <Pill tone="off">Ready</Pill>
                      <Button size="sm" variant="ghost" onClick={() => patch({ engine: "rend" })}>Use for chat</Button>
                    </>
                  )}
                </Row>
                <Row
                  title="llama.cpp"
                  help={
                    snap.engine.external
                      ? `${fileName(snap.engine.external)}${engineSource ? ` · ${engineSource}` : ""} · faster · ${snap.platform === "windows" ? "its peak memory is measured; a limit is optional and off" : "its memory isn't limited by Rend"}`
                      : `Faster external engine. ${snap.platform === "windows" ? "Rend measures its peak memory; limiting it is optional and off." : "Its memory isn't limited by Rend."}`
                  }
                >
                  {snap.running.engine_install ? (
                    <>
                      <span className="font-mono text-[11.5px] text-text-3">{engineProgress ? `${bytes(engineProgress.bytes)} of ${bytes(engineProgress.total)}` : "Starting…"}</span>
                      <Button size="sm" variant="ghost" onClick={() => void call("cancel_engine")}>Cancel</Button>
                    </>
                  ) : (
                    <>
                      {s.engine === "external" && snap.engine.external ? (
                        <Pill tone="ok">Active</Pill>
                      ) : s.engine === "external" ? (
                        <Pill tone="warn">Not set up</Pill>
                      ) : snap.engine.external ? (
                        <Pill tone="off">Ready</Pill>
                      ) : (
                        <Pill tone="off">Not set up</Pill>
                      )}
                      {snap.engine.external && s.engine !== "external" && (
                        <Button size="sm" variant="ghost" onClick={() => patch({ engine: "external" })}>Use for chat</Button>
                      )}
                      {snap.engine.can_install && (
                        <Button size="sm" variant={snap.engine.external ? "outline" : "solid"} onClick={() => void act("install_engine")}>
                          {snap.engine.external ? "Check again" : "Install · 19 MB"}
                        </Button>
                      )}
                      <Button
                        size="sm"
                        variant="ghost"
                        onClick={async () => {
                          const path = await pickFile("Choose the llama.cpp program", snap.platform === "windows" ? [{ name: "Programs", extensions: ["exe"] }] : undefined);
                          if (path) patch({ external_engine: path });
                        }}
                      >
                        Choose file
                      </Button>
                    </>
                  )}
                </Row>
                {s.external_engine && (
                  <Row title="Custom engine file" help={s.external_engine}>
                    <Button size="sm" variant="ghost" onClick={() => patch({ external_engine: "" })}>Use automatic</Button>
                  </Row>
                )}
                {snap.engine.env_stale && (
                  <p className="border-b border-line py-3 text-[12.5px] text-text-3">
                    REND_LLAMA_CLI points at <span className="font-mono">{snap.engine.env_stale}</span>, which isn't there — Rend is ignoring it.
                  </p>
                )}
              </>
            )}
            {section === "boost" && (
              <>
                <Row
                  title="Silent Boost"
                  help={
                    snap.platform === "linux"
                      ? "Asks Linux to read files that open apps are using. Off until you turn it on."
                      : snap.platform === "windows"
                        ? "Switches Windows to the High performance power plan while on, then restores your plan when turned off. Real but modest on this class of PC — `rend silent-boost bench` measures it directly."
                        : `Not available on ${snap.machine.os}.`
                  }
                >
                  <Toggle
                    label="Silent Boost"
                    on={boost}
                    disabled={snap.platform !== "linux" && snap.platform !== "windows"}
                    onChange={async (on) => {
                      try {
                        toast(await call<string>("apply_boost", { on }));
                        setAsked(on);
                      } catch (e) {
                        toast(String(e), "error");
                      }
                    }}
                  />
                </Row>
                {snap.platform === "linux" && (
                  <Row title="Watch folder" help={s.watch_dir || "None chosen"}>
                    <Button size="sm" onClick={async () => { const dir = await pickFolder("Choose a folder to watch"); if (dir) patch({ watch_dir: dir }); }}>Choose…</Button>
                  </Row>
                )}
              </>
            )}
            {section === "license" && (
              <Row title={snap.license === "none" ? "No license imported" : "License file imported"} help="License files aren't signature-checked yet, so importing one doesn't unlock anything.">
                {snap.license === "unverified" && <Pill tone="warn">Unverified</Pill>}
                <Button size="sm" onClick={async () => { const path = await pickFile("Import a license file"); if (path) void act("import_license", { path }); }}>Import file…</Button>
              </Row>
            )}
            {section === "folders" && (
              <>
                <Row title="Models" help={<span className="font-mono text-[12px]">{s.models_dir}</span>}>
                  <Button size="sm" variant="ghost" onClick={() => void call("open_folder", { path: s.models_dir })}>Open</Button>
                  <Button size="sm" onClick={async () => { const dir = await pickFolder("Choose the models folder"); if (dir) patch({ models_dir: dir }); }}>Choose…</Button>
                </Row>
                <Row title="Proof reports" help={<span className="font-mono text-[12px]">{s.reports_dir}</span>}>
                  <Button size="sm" onClick={async () => { const dir = await pickFolder("Choose where reports are saved"); if (dir) patch({ reports_dir: dir }); }}>Choose…</Button>
                </Row>
              </>
            )}
          </div>
        </div>
      </div>
    </>
  );
}
