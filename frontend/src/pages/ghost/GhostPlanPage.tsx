import { useGhostOptimizerQuery } from "../../api/queries";
import { Card, PageHeader, QueryGate, ScientistDetails } from "../../components/ui";
import { arr, nested, num as jnum, rec, str } from "../../lib/json";
import { num } from "../../lib/format";

export function GhostPlanPage() {
  const query = useGhostOptimizerQuery();
  const selected = arr(query.data, "selected_sites") ?? [];
  const checks = nested(query.data, "constraints_check");
  const cal = nested(query.data, "cal_pseudo_blind_validation");
  const milp = nested(cal, "milp_posterior");

  return (
    <div>
      <PageHeader
        title="Where to check next"
        lead="A visit plan picks sites under a cost limit, with at least two sites in each region. First we show how the plan did on check sites."
      />
      <QueryGate isLoading={query.isLoading} error={query.error} onRetry={() => void query.refetch()}>
        <Card>
          <h2 className="font-display text-2xl">Check-site rehearsal</h2>
          <p className="mt-2 text-sm">Share of important losses covered by the chosen plan: {num(jnum(milp, "weighted_loss_capture_share"), 3)}</p>
          <p className="mt-1 text-sm text-muted">This rehearsal uses check sites only.</p>
        </Card>
        <div className="mt-6 grid gap-4 sm:grid-cols-3">
          <Card>
            <p className="text-sm text-muted">Sites chosen</p>
            <p className="mt-2 font-display text-3xl">{jnum(query.data, "selected_count") ?? selected.length}</p>
          </Card>
          <Card>
            <p className="text-sm text-muted">Total cost</p>
            <p className="mt-2 font-display text-3xl">{jnum(query.data, "total_cost") ?? "Unavailable"}</p>
          </Card>
          <Card>
            <p className="text-sm text-muted">Budget kept</p>
            <p className="mt-2 font-display text-3xl">{checks?.budget_ok === true ? "Yes" : checks?.budget_ok === false ? "No" : "Unavailable"}</p>
          </Card>
        </div>
        {selected.length === 0 ? <p className="mt-6 text-muted">No selected sites were returned.</p> : null}
        <ul className="mt-6 space-y-3">
          {selected.map((row, i) => {
            const item = rec(row);
            return (
              <li key={str(item, "site_id") ?? String(i)} className="rounded-xl border border-line bg-white p-4">
                <p className="font-medium">
                  {str(item, "site_id")} · {str(item, "region")}
                </p>
                <p className="mt-1 text-sm text-muted">
                  Cost {jnum(item, "audit_cost") ?? "unavailable"} · expected value {num(jnum(item, "expected_value"), 2)}
                  {jnum(item, "n_genuine_loss") !== null ? ` · likely real declines ${jnum(item, "n_genuine_loss")}` : ""}
                  {jnum(item, "n_ghost_decline") !== null ? ` · possible survey-change declines ${jnum(item, "n_ghost_decline")}` : ""}
                </p>
                {str(item, "rationale") ? (
                  <details className="mt-2 text-sm text-muted">
                    <summary>Scientist note</summary>
                    <p className="mt-1">{str(item, "rationale")}</p>
                  </details>
                ) : null}
              </li>
            );
          })}
        </ul>
        <ScientistDetails>
          <p>Region rule passed: {String(checks?.all_regions_ok ?? "unavailable")}</p>
          <pre className="overflow-x-auto whitespace-pre-wrap text-xs">{JSON.stringify(query.data?.alternatives ?? {}, null, 2)}</pre>
        </ScientistDetails>
      </QueryGate>
    </div>
  );
}
