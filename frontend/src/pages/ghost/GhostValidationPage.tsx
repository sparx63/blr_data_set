import { useGhostCalQuery, useGhostDetectionQuery } from "../../api/queries";
import { Card, PageHeader, QueryGate, ScientistDetails } from "../../components/ui";
import { nested, num as jnum, rec } from "../../lib/json";
import { num, pct } from "../../lib/format";

export function GhostValidationPage() {
  const cal = useGhostCalQuery();
  const detect = useGhostDetectionQuery();
  const waves = nested(cal.data, "per_wave_occupancy_and_rmse");
  const coverage = nested(cal.data, "interval_coverage");
  const trend = nested(cal.data, "trend_classification_eval");

  return (
    <div>
      <PageHeader
        title="Validation"
        lead="Check sites show whether the careful model is more reliable than raw counts. Look at this before reading hidden-site trends."
      />
      <QueryGate isLoading={cal.isLoading} error={cal.error} onRetry={() => void cal.refetch()}>
        <p className="mb-4 text-sm text-muted">Check sites: {jnum(cal.data, "n_cal_sites") ?? "Unavailable"}.</p>
        <div className="grid gap-4 md:grid-cols-2">
          {["W0", "W1", "W2", "W3"].map((wave) => {
            const row = nested(waves, wave);
            return (
              <Card key={wave}>
                <h2 className="font-medium">Survey wave {wave}</h2>
                <p className="mt-2 text-sm">Careful model error: {num(jnum(row, "bayes_site_rmse"), 3)}</p>
                <p className="text-sm">Raw-count error: {num(jnum(row, "naive_site_rmse"), 3)}</p>
              </Card>
            );
          })}
        </div>
        <Card className="mt-6">
          <h2 className="font-display text-2xl">Did the uncertainty ranges hold?</h2>
          <p className="mt-2 text-sm">
            Species and wave groups covered: {pct(jnum(nested(coverage, "species_x_wave_95_coverage"), "coverage_95"), 0)}
          </p>
          <p className="text-sm">Average range width: {num(jnum(coverage, "mean_credible_width"), 3)}</p>
        </Card>
        <Card className="mt-6">
          <h2 className="font-display text-2xl">Trend labels on check sites</h2>
          <p className="mt-2 text-sm">Careful model: {pct(jnum(trend, "bayes_accuracy"), 0)}</p>
          <p className="text-sm">Raw counts: {pct(jnum(trend, "naive_accuracy"), 0)}</p>
        </Card>
        <ScientistDetails>
          <p>Detection model loaded: {detect.data ? "yes" : detect.isLoading ? "loading" : "unavailable"}</p>
          <pre className="overflow-x-auto whitespace-pre-wrap text-xs">{JSON.stringify(rec(detect.data) ?? {}, null, 2)}</pre>
        </ScientistDetails>
      </QueryGate>
    </div>
  );
}
