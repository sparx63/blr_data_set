import { useAdaptionQuery } from "../api/queries";
import { Card, PageHeader, QueryGate, ScientistDetails } from "../components/ui";
import { arr, nested, num as jnum, rec, str } from "../lib/json";
import { pct, when } from "../lib/format";

export function AdaptionPage() {
  const query = useAdaptionQuery();
  const quality = nested(query.data, "quality");
  const explanations = nested(query.data, "explanations_audit");
  const log = arr(query.data, "usage_log") ?? [];

  return (
    <div>
      <PageHeader
        title="Tool usage"
        lead="This page shows whether an optional writing and checking tool was used, and a log of those checks. It does not change the wildlife readings by itself. Live Adaption screenshots from the Mithul account are in the project docs: Free plan, credits 1,000 to 0. On 24 Dec 2026 the dashboard showed three Success datasets: TN Nilgiris bird profiles Gain 87.5%, eco profile queries Gain 105.0%, and weather summaries Gain 71%. Five launched runs were still Running. Adaption Gain is a dataset-curation score, not the wildlife model score. The live quality note below is the usage-log record; the Adaption evaluation endpoint no longer returns that run."
      />
      <QueryGate isLoading={query.isLoading} error={query.error} onRetry={() => void query.refetch()}>
        <div className="grid gap-4 sm:grid-cols-3">
          <Card>
            <p className="text-sm text-muted">Optional tool</p>
            <p className="mt-2 font-display text-3xl">{(query.data as { enabled?: boolean } | undefined)?.enabled ? "On" : "Off"}</p>
          </Card>
          <Card>
            <p className="text-sm text-muted">Logged checks</p>
            <p className="mt-2 font-display text-3xl">{jnum(query.data, "usage_log_count") ?? log.length}</p>
          </Card>
          <Card>
            <p className="text-sm text-muted">Explanation checks passed</p>
            <p className="mt-2 font-display text-3xl">{pct(jnum(explanations, "pass_rate"), 0)}</p>
          </Card>
        </div>
        {quality ? (
          <Card className="mt-6">
            <h2 className="font-display text-2xl">Latest quality run</h2>
            <p className="mt-2 text-sm">Status: {str(quality, "eval_status") ?? "Unavailable"}</p>
            <p className="text-sm">Grade before: {str(quality, "grade_before") ?? "Unavailable"}</p>
            <p className="text-sm">Grade after: {str(quality, "grade_after") ?? "Unavailable"}</p>
            <p className="mt-2 text-sm text-muted">{str(quality, "note")}</p>
          </Card>
        ) : (
          <p className="mt-6 text-muted">Quality details are unavailable.</p>
        )}
        <Card className="mt-6">
          <h2 className="font-display text-2xl">Usage log</h2>
          {log.length === 0 ? <p className="mt-3 text-muted">No usage rows were returned.</p> : null}
          <ul className="mt-3 max-h-96 space-y-2 overflow-y-auto text-sm">
            {log.slice(0, 40).map((row, i) => {
              const item = rec(row);
              return (
                <li key={`${str(item, "timestamp") ?? i}`}>
                  {when(str(item, "timestamp"))} · {str(item, "operation") ?? "operation unavailable"} · {str(item, "status") ?? "status unavailable"}
                </li>
              );
            })}
          </ul>
        </Card>
        <ScientistDetails>
          <pre className="overflow-x-auto whitespace-pre-wrap text-xs">{JSON.stringify(nested(query.data, "twist_audit") ?? {}, null, 2)}</pre>
        </ScientistDetails>
      </QueryGate>
    </div>
  );
}
