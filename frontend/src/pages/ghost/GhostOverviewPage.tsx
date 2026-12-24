import { Link } from "react-router-dom";
import { useGhostCalQuery, useGhostSummaryQuery } from "../../api/queries";
import { Card, PageHeader, QueryGate, ScientistDetails } from "../../components/ui";
import { nested, num as jnum, rec, str } from "../../lib/json";
import { num, pct, trendLabel } from "../../lib/format";

export function GhostOverviewPage() {
  const summary = useGhostSummaryQuery();
  const cal = useGhostCalQuery();
  const calVal = nested(summary.data, "cal_validation") ?? nested(cal.data, "bayesian_oof_cv") ? nested(summary.data, "cal_validation") : null;
  const bayes = nested(calVal, "bayesian_oof_cv") ?? nested(cal.data, "bayesian_oof_cv");
  const naive = nested(calVal, "naive_raw_detection_baseline") ?? nested(cal.data, "naive_raw_detection_baseline");
  const blind = nested(summary.data, "blind_results");
  const counts = rec(blind?.trend_class_counts);
  const trendRows = counts
    ? Object.entries(counts).map(([key, value]) => ({ name: trendLabel(key), value: typeof value === "number" ? value : 0 }))
    : [];

  return (
    <div>
      <PageHeader
        title="Hidden declines"
        lead="This section estimates whether animals became harder to find because they declined, or because surveys changed. These are model estimates with uncertainty, not proof of cause."
      />
      <QueryGate isLoading={summary.isLoading || cal.isLoading} error={summary.error || cal.error} onRetry={() => { void summary.refetch(); void cal.refetch(); }}>
        <p className="mb-6 rounded-lg bg-white p-4 text-sm leading-relaxed text-muted">
          {str(summary.data, "epistemic_note") || str(cal.data, "epistemic_note") || "Occupancy estimates are probabilistic and are not confirmed causal proof."}
        </p>

        <h2 className="font-display text-2xl">First, how well the method worked on check sites</h2>
        <p className="mt-2 text-muted">Check sites (CAL) are inspected before the hidden results (BLIND).</p>
        <div className="mt-4 grid gap-4 sm:grid-cols-2">
          <Card>
            <p className="text-sm text-muted">Careful model, check sites</p>
            <p className="mt-2 text-lg">Error score {num(jnum(bayes, "brier_score"), 3)}</p>
            <p className="text-sm text-muted">Separation {num(jnum(bayes, "auroc"), 3)}</p>
          </Card>
          <Card>
            <p className="text-sm text-muted">Simple raw counts, check sites</p>
            <p className="mt-2 text-lg">Error score {num(jnum(naive, "brier_score"), 3)}</p>
            <p className="text-sm text-muted">Separation {num(jnum(naive, "auroc"), 3)}</p>
          </Card>
        </div>

        <h2 className="mt-10 font-display text-2xl">Then, the hidden sites</h2>
        <div className="mt-4 grid gap-4 sm:grid-cols-3">
          <Card>
            <p className="text-sm text-muted">Average chance an animal is present</p>
            <p className="mt-2 font-display text-3xl">{pct(jnum(blind, "mean_psi"), 0)}</p>
          </Card>
          <Card>
            <p className="text-sm text-muted">Sites chosen for a closer visit</p>
            <p className="mt-2 font-display text-3xl">{jnum(blind, "selected_sites_count") ?? "Unavailable"}</p>
          </Card>
          <Card>
            <p className="text-sm text-muted">Visit cost used</p>
            <p className="mt-2 font-display text-3xl">{jnum(blind, "selected_total_cost") ?? "Unavailable"}</p>
          </Card>
        </div>
        {trendRows.length > 0 ? (
          <Card className="mt-6">
            <h3 className="font-medium">Trend groups on hidden sites</h3>
            <ul className="mt-4 space-y-3">
              {trendRows.map((row) => (
                <li key={row.name}>
                  <div className="flex items-baseline justify-between gap-3 text-sm">
                    <span>{row.name}</span>
                    <span className="font-medium">{row.value}</span>
                  </div>
                  <div className="mt-1 h-2 rounded bg-stone-200">
                    <div className="h-2 rounded bg-forest" style={{ width: `${Math.min(100, (row.value / Math.max(...trendRows.map((r) => r.value), 1)) * 100)}%` }} />
                  </div>
                </li>
              ))}
            </ul>
          </Card>
        ) : null}

        <p className="mt-6 text-sm">
          <Link className="text-forest underline" to="/ghost/validation">
            See the full check-site validation
          </Link>
        </p>
        <ScientistDetails>
          <p>Offline only: {String((summary.data as { offline_only?: boolean } | undefined)?.offline_only ?? "unavailable")}</p>
          <p>Frozen fingerprint: {str(summary.data, "frozen_params_sha256") ?? "unavailable"}</p>
        </ScientistDetails>
      </QueryGate>
    </div>
  );
}
