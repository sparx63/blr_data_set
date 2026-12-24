import { resolveUrl } from "../api/client";
import { useAttributionQuery, useAuditQuery, useReportQuery } from "../api/queries";
import { Card, PageHeader, QueryGate, ScientistDetails } from "../components/ui";
import { rec, str } from "../lib/json";

export function ReportPage() {
  const report = useReportQuery();
  const audit = useAuditQuery();
  const attribution = useAttributionQuery();

  return (
    <div>
      <PageHeader
        title="Report"
        lead="A written summary of the investigation, plus where the recordings came from and how complete the data is."
      />
      <QueryGate isLoading={report.isLoading} error={report.error} onRetry={() => void report.refetch()}>
        {report.data?.available === false ? <p>The report is unavailable.</p> : null}
        <p className="mb-4">
          <a className="text-forest underline" href={resolveUrl("/api/report?format=html")} target="_blank" rel="noreferrer">
            Open the printable report
          </a>
        </p>
        <p className="mb-4 text-sm text-muted">
          The 63% strict known-animal score is not an untouched test result. The audio gate was changed after inspecting errors on the held-out known set. The earlier score was 56% (24 of 43). `/api/drift` is not implemented.
        </p>
        <Card>
          <article className="prose max-w-none whitespace-pre-wrap text-sm leading-relaxed">{report.data?.markdown || "Report text is unavailable."}</article>
        </Card>
      </QueryGate>

      <Card className="mt-6">
        <h2 className="font-display text-2xl">Data completeness</h2>
        {audit.isLoading ? <p className="mt-2 text-muted">Loading…</p> : null}
        {audit.error ? <p className="mt-2 text-muted">Audit is unavailable.</p> : null}
        {audit.data ? (
          <ul className="mt-3 space-y-1 text-sm">
            <li>Rows: {audit.data.rows}</li>
            <li>Duplicate rows: {audit.data.dupe_rows}</li>
            <li>Missing sound files: {audit.data.missing_audio_files}</li>
            <li>Missing photo files: {audit.data.missing_image_files}</li>
          </ul>
        ) : null}
      </Card>

      <Card className="mt-6">
        <h2 className="font-display text-2xl">Recording credits</h2>
        {attribution.isLoading ? <p className="mt-2 text-muted">Loading…</p> : null}
        {attribution.error ? <p className="mt-2 text-muted">Credits are unavailable.</p> : null}
        {attribution.data?.items?.length === 0 ? <p className="mt-2 text-muted">No credit rows were returned.</p> : null}
        <ul className="mt-3 max-h-80 space-y-2 overflow-y-auto text-sm">
          {(attribution.data?.items ?? []).slice(0, 40).map((item, i) => {
            const row = rec(item);
            return (
              <li key={`${str(row, "obs_id") ?? i}`}>
                {str(row, "obs_id") ?? "Recording"} · {str(row, "licence") ?? "licence unavailable"} · {str(row, "attribution") ?? "credit unavailable"}
              </li>
            );
          })}
        </ul>
      </Card>

      <ScientistDetails>
        <p>HTML report path: {report.data?.html_url ?? "unavailable"}.</p>
      </ScientistDetails>
    </div>
  );
}
