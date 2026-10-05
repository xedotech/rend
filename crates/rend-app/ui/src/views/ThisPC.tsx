import { useState, type ReactNode } from "react";
import { call, saveFile } from "../api";
import { TopBar } from "../components/chrome";
import { Button, cx, PageHeader, SectionLabel } from "../components/ui";
import { bytes } from "../format";
import { useUI } from "../store";
import type { Diagnosis } from "../types";

const SEV: Record<Diagnosis["findings"][number]["severity"], { label: string; dot: string }> = {
  limit: { label: "Hardware limit", dot: "bg-bad" },
  check: { label: "Worth a look", dot: "bg-warn" },
  note: { label: "Note", dot: "bg-text-3" },
};

function FactRow({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="grid grid-cols-[140px_minmax(0,1fr)] items-start gap-4 border-b border-line py-3 text-[13px]">
      <span className="text-text-2">{label}</span>
      <span className="min-w-0 leading-relaxed">{children}</span>
    </div>
  );
}

function ProcessorFact({ d }: { d: Diagnosis }) {
  const feats = [
    [d.cpu.features.sse4_2, "SSE4.2"],
    [d.cpu.features.avx, "AVX"],
    [d.cpu.features.avx2, "AVX2"],
    [d.cpu.features.avx512f, "AVX-512F"],
    [d.cpu.features.fma, "FMA"],
  ]
    .filter(([, on]) => on)
    .map(([name]) => name as string);
  return (
    <>
      {d.cpu.name || "Unknown processor"}
      <span className="text-text-3">
        {d.cpu.logical > 0 && ` · ${d.cpu.logical} logical${d.cpu.physical ? ` (${d.cpu.physical} physical)` : ""}`}
        {d.cpu.base_mhz !== null && ` · ${d.cpu.base_mhz} MHz base`}
        {d.cpu.max_mhz_now !== null && ` · ${d.cpu.max_mhz_now} MHz now`}
        {feats.length > 0 && ` · ${feats.join(" ")}`}
      </span>
    </>
  );
}

function MemoryFact({ d }: { d: Diagnosis }) {
  if (d.memory.total_bytes === null) return <>Not measured</>;
  return (
    <>
      {bytes(d.memory.total_bytes)} total{d.memory.available_bytes !== null && ` · ${bytes(d.memory.available_bytes)} free`}
      {d.memory.load_pct !== null && ` · ${d.memory.load_pct}% in use`}
      {d.memory.pagefiles.length === 0 && d.supported && <span className="text-text-3"> · no page file</span>}
    </>
  );
}

function PowerFact({ d }: { d: Diagnosis }) {
  const scheme = d.power.scheme_name ?? (d.power.scheme !== "unknown" ? d.power.scheme.replace("_", " ") : null);
  const battery = d.power.on_battery === true ? `on battery${d.power.battery_pct !== null ? `, ${d.power.battery_pct}%` : ""}` : d.power.on_battery === false ? "plugged in" : null;
  if (!scheme && !battery) return <>Not measured</>;
  return <>{[scheme, battery].filter(Boolean).join(" · ")}</>;
}

function RightNowFact({ d }: { d: Diagnosis }) {
  const parts: string[] = [];
  if (d.current.cpu_pct !== null) parts.push(`CPU ${d.current.cpu_pct}%`);
  if (d.current.processes !== null) parts.push(`${d.current.processes} processes`);
  if (d.startup.enabled !== null) parts.push(`${d.startup.enabled} startup apps enabled`);
  if (d.current.uptime_hours !== null) parts.push(`up ${Math.floor(d.current.uptime_hours / 24)} days`);
  if (parts.length === 0) return <>Not measured</>;
  return (
    <>
      {parts.join(" · ")}
      {(d.current.top_cpu[0] || d.current.top_memory[0]) && (
        <span className="block text-[12px] text-text-3">
          {d.current.top_cpu[0] && `busiest: ${d.current.top_cpu[0].name} (${Math.round(d.current.top_cpu[0].cpu_pct)}%)`}
          {d.current.top_cpu[0] && d.current.top_memory[0] && " · "}
          {d.current.top_memory[0] && `largest: ${d.current.top_memory[0].name} (${bytes(d.current.top_memory[0].bytes)})`}
        </span>
      )}
    </>
  );
}

export function ThisPCView() {
  const { snap, diagnosis, scanning, scanPC, toast } = useUI();
  const [saving, setSaving] = useState(false);
  if (!snap) return null;
  const d = diagnosis;
  const unsupported = d !== null && (!d.supported || snap.platform !== "windows");
  const save = async () => {
    if (!d) return;
    const path = await saveFile("Save this PC report", `${snap.saved.reports_dir}/rend-pc-${d.when_unix}.json`);
    if (!path) return;
    setSaving(true);
    try {
      toast(await call<string>("save_diagnosis", { path }));
    } catch (e) {
      toast(String(e), "error");
    } finally {
      setSaving(false);
    }
  };
  return (
    <>
      <TopBar border={false} />
      <div className="flex min-h-0 flex-1 flex-col gap-7 overflow-y-auto px-8 pb-8">
        <PageHeader title="This PC" />
        <p className="-mt-4 max-w-[70ch] text-[13px] text-text-2">
          Reads facts about this PC and points out likely bottlenecks. It changes nothing.
        </p>
        {!d && (
          <div>
            <Button variant="solid" disabled={scanning} onClick={() => void scanPC()}>
              {scanning ? "Scanning…" : "Scan this PC"}
            </Button>
          </div>
        )}
        {d && (
          <>
            {unsupported && (
              <div className="flex items-center gap-3 border-y border-line py-3 text-[13px] text-text-2">
                <span aria-hidden className="h-1.5 w-1.5 flex-none rounded-full bg-text-3" />
                <span className="flex-1">Full diagnosis is Windows-only in this preview — this report shows basics only.</span>
              </div>
            )}
            <section className="max-w-[860px]">
              <SectionLabel>What stands out</SectionLabel>
              <div className="border-t border-line">
                {d.findings.map((f) => (
                  <div key={f.id} className="flex gap-3 border-b border-line py-3">
                    <span aria-hidden className={cx("mt-[7px] h-1.5 w-1.5 flex-none rounded-full", SEV[f.severity]?.dot ?? "bg-text-3")} />
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-baseline gap-x-3">
                        <span className="text-[13px] font-medium">{f.title}</span>
                        <span className="text-[11.5px] text-text-3">{SEV[f.severity]?.label ?? f.severity}</span>
                      </div>
                      {f.detail && <div className="mt-0.5 text-[12.5px] text-text-2">{f.detail}</div>}
                      {f.next && <div className="mt-0.5 text-[12.5px] text-text-3">{f.next}</div>}
                    </div>
                  </div>
                ))}
              </div>
            </section>
            <section className="max-w-[860px]">
              <SectionLabel>Facts</SectionLabel>
              <div className="border-t border-line">
                <FactRow label="Processor">
                  <ProcessorFact d={d} />
                </FactRow>
                <FactRow label="Memory">
                  <MemoryFact d={d} />
                </FactRow>
                {d.volumes.map((v) => (
                  <FactRow key={v.drive} label={`Storage ${v.drive}`}>
                    {v.filesystem || v.kind}
                    <span className="text-text-3">
                      {(v.media !== "unknown" || v.bus !== "unknown") && ` · ${v.media}${v.bus !== "unknown" ? ` ${v.bus}` : ""}`}
                      {v.model && ` · ${v.model}`}
                      {v.system_drive && " · system"}
                    </span>
                    {` · ${bytes(v.free_bytes)} free of ${bytes(v.total_bytes)}`}
                  </FactRow>
                ))}
                {d.gpus.map((g, i) => (
                  <FactRow key={`${g.name}-${i}`} label="Graphics">
                    {g.name}
                    <span className="text-text-3">
                      {g.driver && ` · driver ${g.driver}`}
                      {g.driver_date && ` · ${g.driver_date}`}
                      {g.dedicated_bytes !== null && ` · ${bytes(g.dedicated_bytes)} dedicated`}
                    </span>
                  </FactRow>
                ))}
                {(d.power.scheme !== "unknown" || d.power.on_battery !== null || d.power.scheme_name) && (
                  <FactRow label="Power">
                    <PowerFact d={d} />
                  </FactRow>
                )}
                {d.supported && (
                  <FactRow label="Right now">
                    <RightNowFact d={d} />
                  </FactRow>
                )}
              </div>
            </section>
            {d.notes.length > 0 && (
              <section className="max-w-[860px]">
                {d.notes.map((n) => (
                  <p key={n} className="max-w-[70ch] pb-1.5 text-[12px] text-text-3">
                    {n}
                  </p>
                ))}
              </section>
            )}
            <div className="flex flex-wrap items-center gap-2">
              <Button onClick={() => void scanPC()} disabled={scanning}>
                {scanning ? "Scanning…" : "Scan again"}
              </Button>
              <Button onClick={() => void save()} disabled={saving}>
                Save report
              </Button>
              <span className="font-mono text-[11.5px] text-text-3">scanned in {(d.duration_ms / 1000).toFixed(1)} s · nothing was changed</span>
            </div>
          </>
        )}
      </div>
    </>
  );
}
