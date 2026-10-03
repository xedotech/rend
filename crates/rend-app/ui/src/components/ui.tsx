import { ChevronDown, Check } from "lucide-react";
import { useEffect, useRef, useState, type ButtonHTMLAttributes, type ReactNode } from "react";

const cx = (...parts: (string | false | null | undefined)[]) => parts.filter(Boolean).join(" ");
export { cx };

type ButtonProps = ButtonHTMLAttributes<HTMLButtonElement> & { variant?: "solid" | "outline" | "ghost" | "danger"; size?: "sm" | "md" };

export function Button({ variant = "outline", size = "md", className, ...rest }: ButtonProps) {
  return (
    <button
      type="button"
      {...rest}
      className={cx(
        "inline-flex items-center justify-center gap-2 rounded-lg font-medium whitespace-nowrap transition-colors disabled:opacity-40 disabled:pointer-events-none",
        size === "md" ? "h-8 px-3.5 text-[13px]" : "h-7 px-2.5 text-[12.5px]",
        variant === "solid" && "bg-invert text-on-invert hover:opacity-90",
        variant === "outline" && "border border-line-2 bg-bg text-text hover:bg-hover",
        variant === "ghost" && "text-text-2 hover:text-text hover:bg-hover",
        variant === "danger" && "border border-bad/50 text-bad hover:bg-bad/10",
        className,
      )}
    />
  );
}

export function IconButton({ label, active, className, children, ...rest }: ButtonHTMLAttributes<HTMLButtonElement> & { label: string; active?: boolean }) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      {...rest}
      className={cx(
        "grid h-8 w-8 flex-none place-items-center rounded-lg text-text-2 transition-colors hover:bg-hover hover:text-text disabled:opacity-40",
        active && "bg-sel text-text",
        className,
      )}
    >
      {children}
    </button>
  );
}

export function Dot({ tone = "ok" }: { tone?: "ok" | "bad" | "warn" | "off" }) {
  return <span aria-hidden className={cx("h-1.5 w-1.5 flex-none rounded-full", tone === "ok" && "bg-ok", tone === "bad" && "bg-bad", tone === "warn" && "bg-warn", tone === "off" && "bg-text-3")} />;
}

export function Pill({ children, tone, mono, className }: { children: ReactNode; tone?: "ok" | "bad" | "warn" | "off"; mono?: boolean; className?: string }) {
  return (
    <span className={cx("inline-flex h-[26px] flex-none items-center gap-2 whitespace-nowrap rounded-full border border-line-2 px-2.5 text-[12px] text-text-2", mono && "font-mono text-[11.5px]", className)}>
      {tone && <Dot tone={tone} />}
      {children}
    </span>
  );
}

export function Kbd({ children }: { children: ReactNode }) {
  return <span className="font-mono text-[11px] text-text-3">{children}</span>;
}

export function Seg<T extends string | number | boolean>({ value, options, onChange, mono, disabled, label }: { value: T; options: [T, string][]; onChange: (v: T) => void; mono?: boolean; disabled?: boolean; label: string }) {
  return (
    <div role="radiogroup" aria-label={label} className={cx("inline-flex h-8 flex-none overflow-hidden rounded-lg border border-line-2", disabled && "pointer-events-none opacity-40")}>
      {options.map(([option, text], i) => (
        <button
          key={String(option)}
          type="button"
          role="radio"
          aria-checked={option === value}
          onClick={() => onChange(option)}
          className={cx(
            "px-3 text-[12.5px] transition-colors",
            mono && "font-mono text-[12px]",
            i > 0 && "border-l border-line-2",
            option === value ? "bg-invert text-on-invert" : "text-text-2 hover:bg-hover hover:text-text",
          )}
        >
          {text}
        </button>
      ))}
    </div>
  );
}

export function Toggle({ on, onChange, disabled, label }: { on: boolean; onChange: (v: boolean) => void; disabled?: boolean; label: string }) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={on}
      aria-label={label}
      disabled={disabled}
      onClick={() => onChange(!on)}
      className={cx("relative h-5 w-[34px] flex-none rounded-full transition-colors disabled:opacity-40", on ? "bg-invert" : "bg-line-2")}
    >
      <span className={cx("absolute top-[3px] h-3.5 w-3.5 rounded-full transition-all", on ? "left-[17px] bg-on-invert" : "left-[3px] bg-bg")} />
    </button>
  );
}

/** A small dropdown: a trigger and a floating list. */
export function Menu<T extends string | number>({ label, value, options, onSelect, mono, footer, align = "left", disabled, placement = "up" }: {
  label: ReactNode;
  value?: T;
  options: { value: T; text: string; hint?: string; disabled?: boolean }[];
  onSelect: (v: T) => void;
  mono?: boolean;
  footer?: { text: string; onClick: () => void };
  align?: "left" | "right";
  disabled?: boolean;
  placement?: "up" | "down";
}) {
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const close = (e: MouseEvent) => !box.current?.contains(e.target as Node) && setOpen(false);
    const key = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    window.addEventListener("mousedown", close);
    window.addEventListener("keydown", key);
    return () => {
      window.removeEventListener("mousedown", close);
      window.removeEventListener("keydown", key);
    };
  }, [open]);
  return (
    <div ref={box} className="relative">
      <button
        type="button"
        disabled={disabled}
        aria-haspopup="listbox"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
        className={cx("inline-flex h-7 min-w-0 items-center gap-1.5 whitespace-nowrap rounded-lg px-2 text-[12.5px] text-text-2 transition-colors hover:bg-hover hover:text-text disabled:opacity-40", mono && "font-mono text-[12px]", open && "bg-hover text-text")}
      >
        <span className="min-w-0 max-w-[230px] truncate">{label}</span>
        <ChevronDown size={13} strokeWidth={1.75} className="flex-none" />
      </button>
      {open && (
        <div
          role="listbox"
          className={cx(
            "rise absolute z-30 min-w-[220px] overflow-hidden rounded-xl border border-line-2 bg-bg p-1 shadow-[0_18px_50px_-20px_rgba(0,0,0,0.5)]",
            placement === "up" ? "bottom-[calc(100%+6px)]" : "top-[calc(100%+6px)]",
            align === "left" ? "left-0" : "right-0",
          )}
        >
          {options.map((o) => (
            <button
              key={String(o.value)}
              type="button"
              role="option"
              aria-selected={o.value === value}
              disabled={o.disabled}
              onClick={() => {
                onSelect(o.value);
                setOpen(false);
              }}
              className="flex w-full items-center gap-3 rounded-lg px-2.5 py-2 text-left text-[13px] text-text hover:bg-hover disabled:opacity-40"
            >
              <span className="min-w-0 flex-1">
                <span className={cx("block truncate", mono && "font-mono text-[12px]")}>{o.text}</span>
                {o.hint && <span className="block truncate text-[11.5px] text-text-3">{o.hint}</span>}
              </span>
              {o.value === value && <Check size={14} strokeWidth={2} />}
            </button>
          ))}
          {footer && (
            <>
              <div className="my-1 h-px bg-line" />
              <button type="button" onClick={() => { footer.onClick(); setOpen(false); }} className="flex w-full rounded-lg px-2.5 py-2 text-left text-[13px] text-text-2 hover:bg-hover hover:text-text">
                {footer.text}
              </button>
            </>
          )}
        </div>
      )}
    </div>
  );
}

/** Peak against a hard limit: a thin track with the limit at its right end. */
export function Gauge({ used, limit, over }: { used: number; limit: number; over?: boolean }) {
  const share = over ? 100 : Math.min(100, (used / Math.max(1, limit)) * 100);
  return (
    <div role="meter" aria-valuemin={0} aria-valuemax={limit} aria-valuenow={used} aria-label="Memory used against the limit" className="relative h-1 rounded-full bg-line-2">
      <div className={cx("absolute inset-y-0 left-0 rounded-full transition-[width] duration-300", over ? "bg-bad" : "bg-text")} style={{ width: `${share}%` }} />
    </div>
  );
}

/** Where the memory went, in grays; untracked memory is hatched. */
export function Stack({ parts }: { parts: { value: number; tone: "m1" | "m2" | "m3" | "hatch" }[] }) {
  const total = parts.reduce((sum, p) => sum + p.value, 0) || 1;
  return (
    <div className="flex h-1.5 gap-[2px]" aria-hidden>
      {parts
        .filter((p) => p.value > 0)
        .map((p, i) => (
          <div key={i} className={cx("h-full rounded-[2px]", p.tone === "m1" && "bg-m1", p.tone === "m2" && "bg-m2", p.tone === "m3" && "bg-m3", p.tone === "hatch" && "hatch")} style={{ width: `${(p.value / total) * 100}%`, minWidth: 3 }} />
        ))}
    </div>
  );
}

export function Swatch({ tone }: { tone: "m1" | "m2" | "m3" | "hatch" }) {
  return <span aria-hidden className={cx("h-2 w-2 flex-none rounded-[2px]", tone === "m1" && "bg-m1", tone === "m2" && "bg-m2", tone === "m3" && "bg-m3", tone === "hatch" && "hatch outline outline-1 -outline-offset-1 outline-text-3")} />;
}

export function PageHeader({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="flex flex-wrap items-center gap-3">
      <h1 className="flex-1 text-[20px] font-semibold tracking-[-0.03em]">{title}</h1>
      {children}
    </div>
  );
}

export function SectionLabel({ children }: { children: ReactNode }) {
  return <div className="pb-2 text-[11.5px] text-text-3">{children}</div>;
}
