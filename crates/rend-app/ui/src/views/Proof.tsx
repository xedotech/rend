import { ChevronRight, Info } from "lucide-react";
import { useEffect, useState } from "react";
import { call, saveFile } from "../api";
import { TopBar } from "../components/chrome";
import { Button, cx, Dot, Gauge, PageHeader, Pill, Seg, Stack, Swatch } from "../components/ui";
import { agoLong, ago, bytes, seconds } from "../format";
import { useUI } from "../store";
import type { ProofRecord } from "../types";

const MiB = 1024 * 1024;
const peakOf = (r: ProofRecord) => (r.enforced ? (r.process_peak ?? r.owner_peak) : r.owner_peak);
const untracked = (r: ProofRecord) => (r.enforced && r.process_peak !== null && r.owner_peak !== null ? Math.max(0, r.process_peak - r.owner_peak) : 0);

function RunRow({ record, selected, onClick }: { record: ProofRecord; selected: boolean; onClick: () => void }) {
  const peak = peakOf(record);
  return (
    <button
      type="button"
      onClick={onClick}
      aria-current={selected}
      className={cx("grid h-[50px] w-full grid-cols-[10px_72px_1fr_80px] items-center gap-3 border-b border-line px-4 text-left transition-colors", selected ? "bg-sel" : "hover:bg-hover")}
    >
      <Dot tone={record.outcome === "fit" ? (record.enforced ? "ok" : "warn") : "bad"} />
      <span className="font-mono text-[12px]">{record.limit_mib} MiB</span>
      <span className="truncate">
        {record.outcome === "fit" ? "Fit" : record.outcome === "did_not_fit" ? "Didn't fit" : "Failed"}
        <span className="ml-2 font-mono text-[11px] text-text-3">{ago(record.when)}</span>
      </span>
      <span className="text-right font-mono text-[12px] text-text-3">{record.outcome === "did_not_fit" ? "at limit" : peak ? bytes(peak) : "–"}</span>
    </button>
  );
}

function Detail({ record, index }: { record: ProofRecord; index: number }) {
  const { snap, toast } = useUI();
  const [why, setWhy] = useState(false);
  const peak = peakOf(record);
  const limit = record.limit_mib * MiB;
  const ratio = record.outcome === "fit" && peak ? record.model_bytes / peak : null;
  const verdict =
    record.outcome === "fit"
      ? record.enforced
        ? `The answer fit inside a ${record.limit_mib} MiB limit.`
        : `The answer stayed inside Rend's ${record.limit_mib} MiB count.`
      : record.outcome === "did_not_fit"
        ? `The answer needed more than ${record.limit_mib} MiB.`
        : "The test couldn't run.";
  const copy = async () => {
    const text = await call<string>("proof_summary", { index });
    await navigator.clipboard.writeText(text);
    toast("Summary copied");
  };
  const report = async () => {
    const path = await saveFile("Save Proof report", `${snap?.saved.reports_dir ?? ""}/rend-proof-${record.when}.json`);
    if (!path) return;
    try {
      toast(await call<string>("save_report", { index, path }));
    } catch (e) {
      toast(String(e), "error");
    }
  };
  return (
    <div className="flex min-w-0 flex-col gap-5 overflow-y-auto px-[30px] py-[26px]">
      <div className="flex flex-wrap items-center gap-2.5">
        {record.outcome === "fit" && <Pill tone={record.enforced ? "ok" : "warn"}>{record.enforced ? "Fit" : "Fit by Rend's count"}</Pill>}
        {record.outcome === "did_not_fit" && <Pill tone="bad">Didn't fit</Pill>}
        {record.outcome === "failed" && <Pill tone="bad">Failed</Pill>}
        <Pill>{record.enforced ? "Enforced by Windows" : "Not enforced by the OS"}</Pill>
        <span className="ml-auto font-mono text-[11.5px] text-text-3">{agoLong(record.when)}</span>
      </div>
      <div>
        <div className="text-[19px] font-medium tracking-[-0.025em]">{verdict}</div>
        <div className="mt-1 text-[13px] text-text-2">
          {record.outcome === "did_not_fit"
            ? record.enforced
              ? "Windows stopped the test process at the limit. Nothing else on your PC was affected."
              : "Rend's engine stopped when it reached its count."
            : record.outcome === "failed"
              ? record.detail
              : !record.enforced
                ? "This system can't enforce the limit yet, so the whole app may have used more."
                : `The ${bytes(record.model_bytes)} model was read straight from disk. Windows can drop those file pages when memory is tight, so they aren't in this number.`}
        </div>
      </div>
      {record.outcome !== "failed" && (
        <div>
          <div className="flex items-baseline gap-3">
            <span className="font-mono text-[44px] font-medium leading-none tracking-[-0.04em]">{record.outcome === "did_not_fit" ? `>${record.limit_mib} MiB` : peak ? bytes(peak) : "–"}</span>
            <span className="text-text-2">{record.enforced ? "committed peak" : "Rend's count"}</span>
          </div>
          <div className="mt-4">
            <Gauge used={peak ?? limit} limit={limit} over={record.outcome === "did_not_fit"} />
            <div className="mt-2 flex justify-between font-mono text-[10.5px] text-text-3">
              {[0, 0.25, 0.5, 0.75, 1].map((f) => (
                <span key={f}>{f === 1 ? `${record.limit_mib} MiB` : String(record.limit_mib * f)}</span>
              ))}
            </div>
          </div>
        </div>
      )}
      {record.outcome === "fit" && (
        <>
          <Stack parts={[{ value: record.weights, tone: "m1" }, { value: record.activations, tone: "m2" }, { value: record.kv, tone: "m3" }, { value: untracked(record), tone: "hatch" }]} />
          <dl className="grid grid-cols-[170px_minmax(0,1fr)] border-t border-line text-[13px]">
            {[
              ["Rend's count", `${bytes(record.owner_peak ?? 0)} · model ${record.weights === 0 ? "from disk" : bytes(record.weights)} · working ${bytes(record.activations)} · conversation ${bytes(record.kv)}`, null],
              ["Not tracked by Rend", record.enforced ? `${bytes(untracked(record))} · runtime, code and buffers` : "Not measured on this system", "hatch"],
              ["Answer", `“The capital of France is” → ${record.answer.trim()}`, null],
              ["Time", `${seconds(record.seconds)} · ${record.tokens} tokens`, null],
              ["Model", `${record.model_name.replace(/\.gguf$/i, "")} · sha256 ${record.model_sha256.slice(0, 6)}…${record.model_sha256.slice(-4)}`, null],
              ["This PC", record.machine, null],
            ].map(([k, v, tone]) => (
              <div key={k as string} className="contents">
                <dt className="flex items-center gap-2 border-b border-line py-2.5 text-text-2">{tone && <Swatch tone="hatch" />}{k}</dt>
                <dd className="selectable m-0 min-w-0 break-words border-b border-line py-2.5 font-mono text-[12.5px] leading-[1.6]">{v}</dd>
              </div>
            ))}
          </dl>
        </>
      )}
      {record.external && (
        <div className="rounded-lg border border-line px-4 py-3">
          <div className="text-[12.5px] font-medium">
            {record.external.engine} under the same {record.limit_mib} MiB limit
          </div>
          <div className="mt-1 text-[12.5px] leading-relaxed text-text-2">
            {record.external.completed
              ? `Finished — committed peak ${bytes(record.external.process_peak ?? 0)}.`
              : `Couldn't run inside it — ${record.external.detail}.`}
            {!record.external.completed && record.external.process_peak !== null
              ? ` It had committed ${bytes(record.external.process_peak)} when Windows stopped it.`
              : ""}
          </div>
        </div>
      )}
      <div className="flex flex-wrap items-center gap-2">
        <Button onClick={() => void copy()}>Copy summary</Button>
        <Button onClick={() => void report()}>Save report</Button>
        {ratio && (
          <Button variant="ghost" onClick={() => setWhy(!why)} aria-expanded={why}>
            <Info size={14} /> Capacity ratio {Math.round(ratio)}×
          </Button>
        )}
      </div>
      {why && ratio && (
        <p className="rise max-w-[60ch] text-[12.5px] leading-relaxed text-text-2">
          The {bytes(record.model_bytes)} model file divided by the {bytes(peak ?? 0)} peak. It shows how much model the engine can work through per byte held. It doesn't mean faster answers or more RAM.
        </p>
      )}
    </div>
  );
}

function Advanced() {
  const [open, setOpen] = useState(false);
  const [result, setResult] = useState<string | null>(null);
  const toast = useUI((s) => s.toast);
  const run = async (kind: string) => {
    try {
      setResult(await call<string>("structural_check", { kind }));
    } catch (e) {
      toast(String(e), "error");
    }
  };
  return (
    <div className="text-[12.5px]">
      <button type="button" onClick={() => setOpen(!open)} aria-expanded={open} className="inline-flex items-center gap-1 text-text-3 hover:text-text">
        <ChevronRight size={14} className={cx("transition-transform", open && "rotate-90")} /> Advanced checks
      </button>
      {open && (
        <div className="rise mt-3 flex flex-col gap-3 pl-5">
          <p className="max-w-[70ch] text-text-3">These read a file through a small buffer. They test Rend's bookkeeping, not whether a model runs.</p>
          <div className="flex gap-2">
            <Button size="sm" onClick={() => void run("file")}>File check</Button>
            <Button size="sm" onClick={() => void run("graphics")}>Graphics memory check</Button>
          </div>
          {result && <pre className="selectable max-w-[80ch] whitespace-pre-wrap font-mono text-[11.5px] text-text-2">{result}</pre>}
        </div>
      )}
    </div>
  );
}

export function ProofView() {
  const { snap, act, proofStage, setView } = useUI();
  const history = snap?.saved.history ?? [];
  const [selected, setSelected] = useState(history.length - 1);
  useEffect(() => setSelected(history.length - 1), [history.length]);
  if (!snap) return null;
  const running = snap.running.proof;
  const ready = !!snap.model?.runs_in_rend;
  const order = history.map((r, i) => [r, i] as const).reverse();
  const current = history[selected] ?? history[history.length - 1];
  return (
    <>
      <TopBar border={false} />
      <div className="flex min-h-0 flex-1 flex-col gap-5 px-8 pb-6">
        <PageHeader title="Proof">
          <span className="text-[12.5px] text-text-3">Memory limit</span>
          <Seg mono label="Memory limit" value={snap.saved.proof_limit_mib} options={[[8, "8"], [16, "16"], [32, "32"], [64, "64"], [128, "128"], [256, "256"], [512, "512"]]} disabled={running} onChange={(v) => void act("update_settings", { patch: { proof_limit_mib: v } })} />
          {running ? (
            <>
              <span className="shimmer text-[12.5px]">{proofStage ?? "Starting…"}</span>
              <Button variant="outline" onClick={() => void call("stop_proof")}>Stop</Button>
            </>
          ) : (
            <Button variant="solid" disabled={!ready} onClick={() => void act("run_proof")}>
              Run · about 20 s
            </Button>
          )}
        </PageHeader>
        {!ready && (
          <div className="flex items-center gap-3 border-y border-line py-3 text-[13px] text-text-2">
            <Dot tone="off" />
            <span className="flex-1">Proof measures a real answer inside a memory limit — it uses Rend's own engine, which needs a Qwen2 model.</span>
            <Button size="sm" onClick={() => setView("models")}>Open Models</Button>
          </div>
        )}
        {history.length === 0 ? (
          <div className="flex flex-1 flex-col items-center justify-center gap-2 pb-16 text-center">
            <div className="text-[15px] font-medium">No runs yet</div>
            <p className="max-w-[46ch] text-[13px] text-text-2">
              Proof answers a short prompt with Rend's engine in a separate process, inside the limit you choose{snap.machine.enforces_limits ? ", enforced by Windows" : ""}. Then it shows the peak and where the memory went.
            </p>
          </div>
        ) : (
          <div className="grid min-h-0 flex-1 grid-cols-[340px_minmax(0,1fr)] overflow-hidden rounded-xl border border-line">
            <div className="flex min-h-0 flex-col border-r border-line">
              <div className="min-h-0 flex-1 overflow-y-auto">
                {order.map(([record, i]) => (
                  <RunRow key={record.when + "-" + i} record={record} selected={i === selected} onClick={() => setSelected(i)} />
                ))}
              </div>
              <div className="border-t border-line px-4 py-3 text-[12px] text-text-3">Graphics memory: no test on this PC yet</div>
            </div>
            {current && <Detail record={current} index={history.indexOf(current)} />}
          </div>
        )}
        <Advanced />
      </div>
    </>
  );
}
