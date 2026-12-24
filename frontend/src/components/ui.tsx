import type { ReactNode } from "react";
import { ApiError } from "../api/client";
import type { ObservationState } from "../api/types";
import { STATE_COLOR, STATE_HELP, STATE_LABEL } from "../lib/format";

export function PageHeader({
  title,
  lead,
  children,
}: {
  title: string;
  lead: string;
  children?: ReactNode;
}) {
  return (
    <header className="mb-8 max-w-3xl">
      <h1 className="font-display text-3xl font-semibold tracking-tight text-ink sm:text-4xl">{title}</h1>
      <p className="mt-3 text-lg leading-relaxed text-muted">{lead}</p>
      {children}
    </header>
  );
}

export function Card({ children, className = "" }: { children: ReactNode; className?: string }) {
  return <section className={`rounded-xl border border-line bg-white p-5 shadow-card ${className}`}>{children}</section>;
}

export function StateBadge({ state }: { state: ObservationState }) {
  return (
    <span
      className="inline-flex items-center gap-2 whitespace-nowrap rounded-full border px-2.5 py-1 text-sm font-medium"
      style={{ borderColor: STATE_COLOR[state], color: STATE_COLOR[state] }}
      title={STATE_HELP[state]}
    >
      <span className="h-2 w-2 rounded-full" style={{ background: STATE_COLOR[state] }} aria-hidden />
      {STATE_LABEL[state]}
    </span>
  );
}

export function PracticeBadge({ note }: { note?: string }) {
  return (
    <span className="inline-flex max-w-full flex-wrap items-center gap-2 rounded-full bg-amber-50 px-2.5 py-1 text-sm text-amber-900">
      <strong className="whitespace-nowrap">Practice data</strong>
      <span className="whitespace-nowrap rounded bg-amber-200 px-1.5 py-0.5 text-xs font-semibold tracking-wide">PROXY DATA</span>
      {note ? <span className="text-amber-800">{note}</span> : null}
    </span>
  );
}

export function SimulatedBadge({ note }: { note?: string }) {
  return (
    <span className="inline-flex flex-wrap items-center gap-2 rounded-full bg-sky-50 px-2.5 py-1 text-sm text-sky-950">
      <strong>Practice example</strong>
      <span className="rounded bg-sky-200 px-1.5 py-0.5 text-xs font-semibold tracking-wide">SIMULATED</span>
      {note ? <span>{note}</span> : null}
    </span>
  );
}

export function LowNBadge({ n, flagged }: { n?: number | null; flagged?: boolean | null }) {
  if (!flagged && (n === null || n === undefined || n >= 30)) return null;
  const size = n !== null && n !== undefined ? ` based on ${n} samples` : "";
  return (
    <span className="inline-flex items-center rounded-full bg-stone-100 px-2.5 py-1 text-sm text-stone-700">
      Small sample{size}. Treat this as a rough guide only (low-n, indicative).
    </span>
  );
}

export function LoadingBlock({ label = "Loading…" }: { label?: string }) {
  return (
    <div className="rounded-xl border border-line bg-white p-8 text-muted" role="status" aria-live="polite">
      {label}
    </div>
  );
}

export function EmptyBlock({ message }: { message: string }) {
  return (
    <div className="rounded-xl border border-dashed border-line bg-white p-8 text-muted" role="status">
      {message}
    </div>
  );
}

export function ErrorBlock({ error, onRetry }: { error: unknown; onRetry?: () => void }) {
  const api = error instanceof ApiError ? error : null;
  const message = error instanceof Error ? error.message : "Something went wrong.";
  return (
    <div className="rounded-xl border border-red-200 bg-red-50 p-5 text-red-950" role="alert">
      <p className="font-medium">Could not load this page.</p>
      <p className="mt-2 text-sm leading-relaxed">{message}</p>
      {api ? (
        <p className="mt-2 text-sm">
          URL: {api.url}
          <br />
          Status: {api.status === null ? "no response" : api.status}
        </p>
      ) : null}
      {onRetry ? (
        <button
          type="button"
          className="mt-4 rounded-md bg-forest px-3 py-2 text-sm font-medium text-white"
          onClick={onRetry}
        >
          Try again
        </button>
      ) : null}
    </div>
  );
}

export function QueryGate({
  isLoading,
  error,
  isEmpty,
  emptyMessage,
  onRetry,
  children,
}: {
  isLoading: boolean;
  error: unknown;
  isEmpty?: boolean;
  emptyMessage?: string;
  onRetry?: () => void;
  children: ReactNode;
}) {
  if (isLoading) return <LoadingBlock />;
  if (error) return <ErrorBlock error={error} onRetry={onRetry} />;
  if (isEmpty) return <EmptyBlock message={emptyMessage ?? "No records were returned."} />;
  return <>{children}</>;
}

export function ScientistDetails({ title = "Details for scientists", children }: { title?: string; children: ReactNode }) {
  return (
    <details className="mt-6 rounded-xl border border-line bg-white p-4">
      <summary className="cursor-pointer font-medium text-ink">{title}</summary>
      <div className="mt-4 space-y-3 text-sm leading-relaxed text-muted">{children}</div>
    </details>
  );
}

export function Unavailable({ what }: { what: string }) {
  return <p className="text-sm text-muted">{what} is unavailable from the API.</p>;
}

export function Field({ label, value }: { label: string; value: ReactNode }) {
  return (
    <div>
      <dt className="text-sm text-muted">{label}</dt>
      <dd className="mt-0.5 text-ink">{value ?? "Unavailable"}</dd>
    </div>
  );
}
