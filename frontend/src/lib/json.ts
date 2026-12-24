export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function rec(value: unknown): Record<string, unknown> | null {
  return isRecord(value) ? value : null;
}

export function str(obj: unknown, key: string): string | null {
  const r = rec(obj);
  if (!r) return null;
  const v = r[key];
  return typeof v === "string" ? v : null;
}

export function num(obj: unknown, key: string): number | null {
  const r = rec(obj);
  if (!r) return null;
  const v = r[key];
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

export function bool(obj: unknown, key: string): boolean | null {
  const r = rec(obj);
  if (!r) return null;
  const v = r[key];
  return typeof v === "boolean" ? v : null;
}

export function arr(obj: unknown, key: string): unknown[] | null {
  const r = rec(obj);
  if (!r) return null;
  const v = r[key];
  return Array.isArray(v) ? v : null;
}

export function nested(obj: unknown, key: string): Record<string, unknown> | null {
  const r = rec(obj);
  if (!r) return null;
  return rec(r[key]);
}

export function strList(obj: unknown, key: string): string[] {
  const list = arr(obj, key);
  if (!list) return [];
  return list.filter((item): item is string => typeof item === "string");
}
