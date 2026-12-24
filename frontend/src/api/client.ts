const DEFAULT_API = "https://beyond-the-canopy.onrender.com";
export const WAKE_MS = 60_000;

export class ApiError extends Error {
  url: string;
  status: number | null;

  constructor(message: string, url: string, status: number | null) {
    super(message);
    this.name = "ApiError";
    this.url = url;
    this.status = status;
  }
}

export function getApiBase(): string {
  const fromEnv = import.meta.env.VITE_API_BASE || import.meta.env.VITE_API_BASE_URL;
  const base = (fromEnv && fromEnv.trim()) || DEFAULT_API;
  return base.replace(/\/$/, "");
}

export function resolveUrl(path: string): string {
  if (path.startsWith("http://") || path.startsWith("https://")) return path;
  const base = getApiBase();
  return `${base}${path.startsWith("/") ? path : `/${path}`}`;
}

function errorMessage(url: string, status: number | null, detail?: string): string {
  const statusText = status === null ? "no response" : String(status);
  return detail ? `${detail} (${url}, status ${statusText})` : `Request failed for ${url} (status ${statusText})`;
}

async function parseErrorDetail(res: Response): Promise<string | undefined> {
  try {
    const data: unknown = await res.clone().json();
    if (data && typeof data === "object" && "detail" in data) {
      const detail = (data as { detail: unknown }).detail;
      if (typeof detail === "string") return detail;
    }
  } catch {
    /* ignore non-json */
  }
  return undefined;
}

export async function apiGet<T>(path: string, init?: RequestInit): Promise<T> {
  const url = resolveUrl(path);
  let res: Response;
  try {
    res = await fetch(url, { ...init, method: init?.method ?? "GET" });
  } catch (err) {
    const reason = err instanceof Error ? err.message : "network error";
    throw new ApiError(errorMessage(url, null, reason), url, null);
  }
  if (!res.ok) {
    const detail = await parseErrorDetail(res);
    throw new ApiError(errorMessage(url, res.status, detail), url, res.status);
  }
  return (await res.json()) as T;
}

export async function apiSend<T>(path: string, body: unknown, method = "POST"): Promise<T> {
  return apiGet<T>(path, {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export async function apiForm<T>(path: string, body: FormData): Promise<T> {
  const url = resolveUrl(path);
  let res: Response;
  try {
    res = await fetch(url, { method: "POST", body });
  } catch (err) {
    const reason = err instanceof Error ? err.message : "network error";
    throw new ApiError(errorMessage(url, null, reason), url, null);
  }
  if (!res.ok) {
    const detail = await parseErrorDetail(res);
    throw new ApiError(errorMessage(url, res.status, detail), url, res.status);
  }
  return (await res.json()) as T;
}

export async function apiDownload(path: string, filename: string): Promise<void> {
  const url = resolveUrl(path);
  let res: Response;
  try {
    res = await fetch(url);
  } catch (err) {
    const reason = err instanceof Error ? err.message : "network error";
    throw new ApiError(errorMessage(url, null, reason), url, null);
  }
  if (!res.ok) {
    const detail = await parseErrorDetail(res);
    throw new ApiError(errorMessage(url, res.status, detail), url, res.status);
  }
  const blob = await res.blob();
  const href = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = href;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(href);
}

export async function wakeHealthCheck(
  onTick?: (elapsedMs: number) => void,
): Promise<{ data: unknown; url: string }> {
  const url = resolveUrl("/api/health");
  const started = Date.now();
  let lastStatus: number | null = null;
  let lastDetail = "Starting the server";

  while (Date.now() - started < WAKE_MS) {
    onTick?.(Date.now() - started);
    try {
      const controller = new AbortController();
      const timer = window.setTimeout(() => controller.abort(), 12_000);
      const res = await fetch(url, { signal: controller.signal });
      window.clearTimeout(timer);
      lastStatus = res.status;
      if (res.ok) {
        return { data: await res.json(), url };
      }
      lastDetail = (await parseErrorDetail(res)) ?? `HTTP ${res.status}`;
    } catch (err) {
      lastStatus = null;
      lastDetail = err instanceof Error ? err.message : "network error";
    }
    await new Promise((resolve) => window.setTimeout(resolve, 2000));
  }

  throw new ApiError(errorMessage(url, lastStatus, lastDetail), url, lastStatus);
}

export function mediaKindUrl(kind: "audio" | "image" | "crop" | "spectrogram" | "spectrogram_json", obsId: string, ext: string): string {
  return resolveUrl(`/api/media/${kind}/${obsId}${ext}`);
}

export function qs(params: Record<string, string | number | boolean | null | undefined>): string {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value === null || value === undefined || value === "") continue;
    search.set(key, String(value));
  }
  const text = search.toString();
  return text ? `?${text}` : "";
}
