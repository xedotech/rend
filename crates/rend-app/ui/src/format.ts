// Same rules as src/format.rs: binary units, no trailing ".0".
export function bytes(b: number): string {
  const units = ["B", "KiB", "MiB", "GiB", "TiB"];
  let value = b;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  if (unit === 0) return `${b} B`;
  const tenths = Math.round(value * 10);
  return value < 10 && tenths % 10 !== 0 ? `${value.toFixed(1)} ${units[unit]}` : `${Math.round(value)} ${units[unit]}`;
}

/** "now", "5m", "2h", "3d" */
export function ago(when: number): string {
  const seconds = Math.max(0, Math.floor(Date.now() / 1000) - when);
  if (seconds < 60) return "now";
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m`;
  if (seconds < 86400) return `${Math.floor(seconds / 3600)}h`;
  return `${Math.floor(seconds / 86400)}d`;
}

export function agoLong(when: number): string {
  const short = ago(when);
  if (short === "now") return "just now";
  const n = parseInt(short, 10);
  const unit = short.endsWith("m") ? "min" : short.endsWith("h") ? "h" : "days";
  return `${n} ${unit} ago`;
}

export function fileName(path: string): string {
  return path.split(/[\\/]/).pop() ?? path;
}

export function seconds(s: number): string {
  if (s < 60) return `${s.toFixed(1)} s`;
  return `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;
}

export const shortcut = (key: string, platform: string) => (platform === "macos" ? `⌘${key}` : `Ctrl ${key}`);
