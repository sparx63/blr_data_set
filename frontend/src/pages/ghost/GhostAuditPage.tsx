import { useGhostAuditQuery } from "../../api/queries";
import { Card, PageHeader, QueryGate, ScientistDetails } from "../../components/ui";
import { nested, num as jnum } from "../../lib/json";

export function GhostAuditPage() {
  const query = useGhostAuditQuery();
  const raw = nested(query.data, "raw_row_counts");
  const dedupe = nested(query.data, "deduplication");
  const parsing = nested(query.data, "parsing_and_missing");
  const effort = nested(query.data, "effort_and_suspect");
  const joins = nested(query.data, "join_checks");
  const reported = nested(parsing, "reported_detection");

  return (
    <div>
      <PageHeader
        title="Data check"
        lead="Before any trend is trusted, the survey tables are cleaned. Blank detections stay missing. They are not treated as zero animals."
      />
      <QueryGate isLoading={query.isLoading} error={query.error} onRetry={() => void query.refetch()}>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          <Stat label="Sites in the raw tables" value={jnum(raw, "sites")} />
          <Stat label="Survey rows" value={jnum(raw, "surveys")} />
          <Stat label="Duplicate rows dropped" value={jnum(dedupe, "total_rows_dropped")} />
          <Stat label="Blank detections kept as missing" value={jnum(reported, "blanks_or_na_to_missing")} />
          <Stat label="Surveys that did not run, set aside" value={jnum(effort, "surveys_did_not_run_excluded")} />
          <Stat label="Detections on surveys that were not run" value={jnum(effort, "suspect_detections_on_unrun_surveys")} />
        </div>
        <Card className="mt-6">
          <h2 className="font-display text-2xl">Join check</h2>
          <p className="mt-2 text-sm">
            Tables joined without silent loss: {joins && "joins_zero_loss_verified" in joins ? String(joins.joins_zero_loss_verified) : "Unavailable"}
          </p>
        </Card>
        <ScientistDetails>
          <pre className="overflow-x-auto whitespace-pre-wrap text-xs">{JSON.stringify(query.data ?? {}, null, 2)}</pre>
        </ScientistDetails>
      </QueryGate>
    </div>
  );
}

function Stat({ label, value }: { label: string; value: number | null }) {
  return (
    <Card>
      <p className="text-sm text-muted">{label}</p>
      <p className="mt-2 font-display text-3xl">{value ?? "Unavailable"}</p>
    </Card>
  );
}
