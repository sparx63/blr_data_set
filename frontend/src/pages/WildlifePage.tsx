import { useXcOpenSetQuery } from "../api/queries";
import { Card, LowNBadge, PageHeader, QueryGate, ScientistDetails } from "../components/ui";
import { arr, nested, num as jnum, rec, str } from "../lib/json";
import { num, pct, prettyName } from "../lib/format";

export function WildlifePage() {
  const query = useXcOpenSetQuery();
  const summary = nested(query.data, "summary");
  const auroc = nested(summary, "auroc");
  const runs = arr(query.data, "runs") ?? [];

  return (
    <div>
      <PageHeader
        title="Real wildlife test"
        lead="This test uses real bird recordings from India. Some species were hidden from training to see whether the system would notice they were unfamiliar."
      />
      <QueryGate isLoading={query.isLoading} error={query.error} onRetry={() => void query.refetch()}>
        {query.data && (query.data as { available?: boolean }).available === false ? (
          <p>This test is unavailable in the current deployment.</p>
        ) : (
          <>
            <div className="grid gap-4 sm:grid-cols-3">
              <Card>
                <p className="text-sm text-muted">Recordings</p>
                <p className="mt-2 font-display text-3xl">{jnum(query.data, "total_recordings") ?? "Unavailable"}</p>
              </Card>
              <Card>
                <p className="text-sm text-muted">Hidden-species tests</p>
                <p className="mt-2 font-display text-3xl">{jnum(query.data, "n_held_out_sets") ?? "Unavailable"}</p>
              </Card>
              <Card>
                <p className="text-sm text-muted">Average separation score</p>
                <p className="mt-2 font-display text-3xl">{num(jnum(auroc, "mean"), 2)}</p>
              </Card>
            </div>
            <p className="mt-4 text-sm text-muted">{str(query.data, "pretrained_encoder_disclosure")}</p>
            <div className="mt-6 grid gap-4">
              {runs.map((run, i) => {
                const r = rec(run);
                const sizes = nested(r, "sample_sizes");
                return (
                  <Card key={str(r, "set_name") ?? String(i)}>
                    <h2 className="font-display text-xl">{prettyName(str(r, "set_name"))}</h2>
                    <p className="mt-2 text-sm text-muted">{str(r, "family_pair_note")}</p>
                    <p className="mt-2 text-sm">Separation score: {num(jnum(r, "auroc"), 3)}</p>
                    <p className="text-sm">Hidden animals flagged: {pct(jnum(r, "unknown_detection_at_90_known_recall"), 0)}</p>
                    <div className="mt-2">
                      <LowNBadge n={jnum(sizes, "n_test_unknown")} flagged={Boolean(sizes && (sizes as { low_n_indicative?: boolean }).low_n_indicative)} />
                    </div>
                  </Card>
                );
              })}
            </div>
            {runs.length === 0 ? <p className="mt-4 text-muted">No test runs were returned.</p> : null}
          </>
        )}
        <ScientistDetails>
          <p>{str(query.data, "threshold_selection_note")}</p>
          <p>{str(query.data, "source")}</p>
        </ScientistDetails>
      </QueryGate>
    </div>
  );
}
