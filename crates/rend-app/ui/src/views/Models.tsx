import { Download, FileBox, FolderOpen, MoreHorizontal, Plus, Search, Trash2 } from "lucide-react";
import { useEffect, useState } from "react";
import { call, pickFile } from "../api";
import { TopBar } from "../components/chrome";
import { Button, IconButton, PageHeader, Pill, SectionLabel } from "../components/ui";
import { bytes } from "../format";
import { useUI } from "../store";
import type { Library, ModelRow } from "../types";

function Tags({ row }: { row: { is_model: boolean; runs_in_rend: boolean } }) {
  if (!row.is_model) return <span className="inline-flex h-[22px] items-center rounded-md border border-bad/40 px-2 text-[11.5px] text-bad">Can't run</span>;
  return (
    <span className="flex gap-1.5">
      {row.runs_in_rend && <span className="inline-flex h-[22px] items-center rounded-md border border-line-2 px-2 text-[11.5px] text-text-2">Rend engine</span>}
      <span className="inline-flex h-[22px] items-center rounded-md border border-line-2 px-2 text-[11.5px] text-text-2">llama.cpp</span>
    </span>
  );
}

function FileRow({ row, inUse, onChange }: { row: ModelRow; inUse: boolean; onChange: () => void }) {
  const { act, snap } = useUI();
  const [menu, setMenu] = useState(false);
  const [confirm, setConfirm] = useState(false);
  const busy = snap?.running.chat_session !== null;
  return (
    <div className="border-b border-line">
      <div className="group grid h-[62px] grid-cols-[28px_minmax(0,1fr)_96px_190px_120px] items-center gap-3.5">
        <FileBox size={16} strokeWidth={1.75} className="text-text-3" />
        <div className="min-w-0">
          <div className="selectable truncate font-mono text-[13px] font-medium" title={row.path}>{row.name}</div>
          <div className="truncate text-[12px] text-text-3">{row.describe}</div>
        </div>
        <span className="font-mono text-[12px] text-text-2">{bytes(row.bytes)}</span>
        <Tags row={row} />
        <div className="relative flex items-center justify-end gap-1">
          {inUse ? (
            <Pill tone="ok">In use</Pill>
          ) : (
            row.is_model && (
              <Button size="sm" disabled={busy} onClick={() => void act("use_model", { path: row.path })}>
                Use
              </Button>
            )
          )}
          <IconButton label="More actions" onClick={() => setMenu(!menu)}>
            <MoreHorizontal size={16} />
          </IconButton>
          {menu && (
            <div className="rise absolute right-0 top-[calc(100%+4px)] z-30 w-44 rounded-xl border border-line-2 bg-bg p-1 shadow-[0_18px_50px_-20px_rgba(0,0,0,0.5)]" onMouseLeave={() => setMenu(false)}>
              <button type="button" className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left hover:bg-hover" onClick={() => { setMenu(false); void call("show_in_folder", { path: row.path }); }}>
                <FolderOpen size={14} /> Show in folder
              </button>
              <button type="button" className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-bad hover:bg-hover" onClick={() => { setMenu(false); setConfirm(true); }}>
                <Trash2 size={14} /> Delete…
              </button>
            </div>
          )}
        </div>
      </div>
      {confirm && (
        <div className="rise mb-3 flex items-center gap-3 rounded-lg bg-sel px-3.5 py-2.5 text-[13px]">
          <span className="flex-1">
            Delete <span className="font-mono">{row.name}</span>? This frees {bytes(row.bytes)} and can't be undone.
          </span>
          <Button size="sm" variant="danger" onClick={() => void act("delete_model", { path: row.path }).then(() => { setConfirm(false); onChange(); })}>
            Delete file
          </Button>
          <Button size="sm" variant="ghost" onClick={() => setConfirm(false)}>
            Keep
          </Button>
        </div>
      )}
    </div>
  );
}

export function ModelsView() {
  const { snap, act, download, toast } = useUI();
  const [library, setLibrary] = useState<Library | null>(null);
  const [filter, setFilter] = useState("");
  const reload = () => void call<Library>("library").then(setLibrary).catch((e) => toast(String(e), "error"));
  useEffect(reload, [snap?.saved.models_dir, snap?.saved.model, snap?.running.download]);
  if (!snap) return null;
  const files = (library?.files ?? []).filter((f) => f.name.toLowerCase().includes(filter.toLowerCase()));
  const curated = library?.curated;
  const add = async () => {
    const path = await pickFile("Choose a model file", [{ name: "Model files", extensions: ["gguf"] }], snap.saved.models_dir);
    if (path && (await act("use_model", { path }))) reload();
  };
  return (
    <>
      <TopBar border={false} />
      <div className="flex min-h-0 flex-1 flex-col gap-7 overflow-y-auto px-8 pb-8">
        <PageHeader title="Models">
          <label className="flex h-8 w-60 items-center gap-2 rounded-lg border border-line-2 px-2.5 text-text-3 focus-within:border-text-3">
            <Search size={14} />
            <input value={filter} onChange={(e) => setFilter(e.target.value)} placeholder="Filter" aria-label="Filter models" className="w-full bg-transparent text-[13px] text-text outline-none placeholder:text-text-3" />
          </label>
          <Button onClick={() => void add()}>
            <Plus size={14} /> Add from disk
          </Button>
        </PageHeader>
        <section>
          <SectionLabel>On this PC · {library?.dir ?? snap.saved.models_dir}</SectionLabel>
          <div className="border-t border-line">
            {files.length === 0 && (
              <div className="py-5 text-[13px] text-text-3">
                {filter ? "No model names match." : "No model files in this folder yet — a model is the file chat answers from. Download the starter one below or add a .gguf of your own."}
              </div>
            )}
            {files.map((row) => (
              <FileRow key={row.path} row={row} inUse={row.path === snap.saved.model} onChange={reload} />
            ))}
          </div>
        </section>
        {curated && (
          <section>
            <SectionLabel>Available</SectionLabel>
            <div className="grid h-[66px] grid-cols-[28px_minmax(0,1fr)_96px_190px_auto] items-center gap-3.5 border-y border-line">
              <Download size={16} strokeWidth={1.75} className="text-text-3" />
              <div className="min-w-0">
                <div className="truncate text-[13px] font-medium">{curated.name}</div>
                <div className="truncate text-[12px] text-text-3">
                  {curated.source} · Q3_K_M · checked by SHA-256 {curated.sha256.slice(0, 8)}…
                </div>
              </div>
              <span className="font-mono text-[12px] text-text-2">{bytes(curated.bytes)}</span>
              <Tags row={{ is_model: true, runs_in_rend: true }} />
              <div className="flex items-center justify-end gap-2">
                {snap.running.download ? (
                  <>
                    <div className="w-28">
                      <div className="h-1 overflow-hidden rounded-full bg-line-2">
                        <div className="h-full bg-text transition-[width]" style={{ width: `${download ? (download.bytes / download.total) * 100 : 0}%` }} />
                      </div>
                      <div className="mt-1 font-mono text-[10.5px] text-text-3">{download ? `${bytes(download.bytes)} of ${bytes(download.total)}` : "Starting…"}</div>
                    </div>
                    <Button size="sm" variant="ghost" onClick={() => void call("cancel_download")}>Cancel</Button>
                  </>
                ) : curated.downloaded ? (
                  curated.path === snap.saved.model ? (
                    <span className="text-[12.5px] text-text-3">Downloaded</span>
                  ) : (
                    <Button size="sm" onClick={() => void act("use_model", { path: curated.path })}>Use</Button>
                  )
                ) : (
                  <Button size="sm" variant="solid" onClick={() => void act("download_model")}>Download</Button>
                )}
              </div>
            </div>
          </section>
        )}
      </div>
    </>
  );
}
