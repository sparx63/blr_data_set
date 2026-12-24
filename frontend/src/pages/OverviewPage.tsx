import { Link } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { useHealthQuery, useMetricsQuery } from "../api/queries";
import { CONTRACT_GAPS } from "../api/types";
import { Card, LowNBadge, PageHeader, PracticeBadge, QueryGate, ScientistDetails } from "../components/ui";
import { bool, nested, num as jnum } from "../lib/json";
import { num, pct, STATE_LABEL } from "../lib/format";

export function OverviewPage() {
  const health = useHealthQuery();
  const metrics = useMetricsQuery();

  const counts = metrics.data?.state_counts;
  const dataset = metrics.data?.dataset;
  const isProxy = bool(dataset, "is_proxy_data") === true || health.data?.data_mode === "proxy" || health.data?.data_mode === "working";
  const strict = nested(metrics.data?.accuracy_reconciliation, "strict_end_to_end");
  const nStrict = jnum(strict, "n");
  const lowN = bool(strict, "low_n_indicative");

  const chart = counts
    ? [
        { name: STATE_LABEL.known, value: counts.known ?? 0 },
        { name: STATE_LABEL.potential_unknown, value: counts.potential_unknown ?? 0 },
        { name: STATE_LABEL.ambiguous, value: counts.ambiguous ?? 0 },
        { name: STATE_LABEL.noise, value: counts.noise ?? 0 },
      ]
    : [];

  return (
    <div>
      <PageHeader
        title="Wildlife recordings, in plain words"
        lead="This page summarises sounds and camera photos from Nilgiris sites. It helps people see what looks familiar, what needs a closer look, and what is not an animal."
      />

      <QueryGate
        isLoading={metrics.isLoading || health.isLoading}
        error={metrics.error || health.error}
        onRetry={() => {
          void metrics.refetch();
          void health.refetch();
        }}
      >
        {isProxy ? (
          <p className="mb-6">
            <PracticeBadge note="These public recordings were not captured by paired forest sensors. Site names are practice labels." />
          </p>
        ) : null}

        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
          <CountCard to="/recognition?state=known" label="Known species" value={counts?.known} color="#16A34A" />
          <CountCard to="/recognition?state=potential_unknown" label="Needs a closer look" value={counts?.potential_unknown} color="#D97706" />
          <CountCard to="/recognition?state=ambiguous" label="Unclear" value={counts?.ambiguous} color="#7C3AED" />
          <CountCard to="/recognition?state=noise" label="Not an animal" value={counts?.noise} color="#64748B" />
        </div>

        <div className="mt-8 grid gap-6 lg:grid-cols-2">
          <Card>
            <h2 className="font-display text-2xl">How the recordings split</h2>
            <p className="mt-2 text-muted">Each recording is placed in one of four groups.</p>
            <div className="mt-4 h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chart}>
                  <CartesianGrid stroke="#e6ece7" vertical={false} />
                  <XAxis dataKey="name" tick={{ fontSize: 11 }} interval={0} angle={-18} textAnchor="end" height={60} />
                  <YAxis allowDecimals={false} />
                  <Tooltip />
                  <Bar dataKey="value" fill="#1f6b4a" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Card>
          <Card>
            <h2 className="font-display text-2xl">A few key results</h2>
            <ul className="mt-4 space-y-4 text-base leading-relaxed">
              <li>
                On a held-out check of known animals, the careful full process was right{" "}
                <strong>{pct(metrics.data?.strict_end_to_end, 0)}</strong> of the time
                {nStrict !== null ? ` (sample size ${nStrict})` : ""}.
                This 63% score is not an untouched test result. The audio gate was changed after inspecting errors on that same held-out set. The earlier score was 56% (24 of 43).
                <div className="mt-2">
                  <LowNBadge n={nStrict} flagged={lowN} />
                </div>
              </li>
              <li>
                About <strong>{pct(metrics.data?.unknown_recall, 0)}</strong> of held-out unknown animals were flagged for a closer look.
              </li>
              <li>
                Satellite habitat is shown only as background. It cannot detect animals.
              </li>
              <li>
                Items marked “Needs a closer look” are potential discoveries: acoustic signatures or visual patterns that still need expert review.
              </li>
            </ul>
          </Card>
        </div>

        <ScientistDetails>
          <p>Records: {metrics.data?.n_records ?? "unavailable"}.</p>
          <p>Known-species accuracy: {num(metrics.data?.known_accuracy, 4)}. Open-set AUROC: {num(metrics.data?.openset_auroc, 4)}.</p>
          <p>Audio model: {health.data?.models.audio_primary ?? health.data?.models.audio ?? "unavailable"}.</p>
          <p>Vision encoder: {health.data?.models.vision_encoder ?? "unavailable"}.</p>
          <p>Last run: {health.data?.last_run_at ?? "unavailable"}.</p>
          <p className="font-medium text-ink">Contract gaps</p>
          <ul className="list-disc pl-5">
            {CONTRACT_GAPS.map((gap) => (
              <li key={gap}>{gap}</li>
            ))}
          </ul>
        </ScientistDetails>
      </QueryGate>
    </div>
  );
}

function CountCard({ to, label, value, color }: { to: string; label: string; value?: number; color: string }) {
  return (
    <Link to={to} className="rounded-xl border border-line bg-white p-5 shadow-card hover:border-forest">
      <p className="text-sm text-muted">{label}</p>
      <p className="mt-2 font-display text-4xl" style={{ color }}>
        {value ?? "—"}
      </p>
    </Link>
  );
}
