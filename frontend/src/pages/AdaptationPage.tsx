import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { useAdaptionQuery, useBeforeAfterQuery, useRunStatusQuery } from "../api/queries";
import { Card, LowNBadge, PageHeader, QueryGate, ScientistDetails } from "../components/ui";
import { nested, num as jnum, bool } from "../lib/json";
import { num, pct } from "../lib/format";

export function AdaptationPage() {
  const ba = useBeforeAfterQuery();
  const adaption = useAdaptionQuery();
  const run = useRunStatusQuery();
  const old = nested(ba.data, "old_test_known");
  const before = nested(old, "before");
  const after = nested(old, "after");
  const intrusion = nested(ba.data, "new_class_intrusion");
  const runtime = nested(ba.data, "runtime");

  const chart = [
    { name: "Before", value: jnum(before, "accuracy") ?? 0 },
    { name: "After", value: jnum(after, "accuracy") ?? 0 },
  ];

  return (
    <div>
      <PageHeader
        title="Adaptation"
        lead="This page shows whether adding newly noticed patterns changed how well the system still recognises animals it already knew. The 63% known-animal score is not an untouched test result: the audio gate was changed after inspecting errors on that same held-out set. The earlier score was 56%."
      />
      <QueryGate isLoading={ba.isLoading} error={ba.error} onRetry={() => void ba.refetch()}>
        <div className="grid gap-4 sm:grid-cols-3">
          <Card>
            <p className="text-sm text-muted">Known animals, before</p>
            <p className="mt-2 font-display text-3xl">{pct(jnum(before, "accuracy"), 0)}</p>
            <LowNBadge n={jnum(before, "n")} flagged={bool(before, "low_n_indicative")} />
          </Card>
          <Card>
            <p className="text-sm text-muted">Known animals, after</p>
            <p className="mt-2 font-display text-3xl">{pct(jnum(after, "accuracy"), 0)}</p>
            <LowNBadge n={jnum(after, "n")} flagged={bool(after, "low_n_indicative")} />
          </Card>
          <Card>
            <p className="text-sm text-muted">Known animals wrongly treated as unknown</p>
            <p className="mt-2 font-display text-3xl">
              {jnum(intrusion, "old_known_intruded_into_unknown_count") ?? "—"}
              {jnum(intrusion, "old_test_known_total") !== null ? ` / ${jnum(intrusion, "old_test_known_total")}` : ""}
            </p>
          </Card>
        </div>

        <Card className="mt-6">
          <h2 className="font-display text-2xl">Before and after</h2>
          <div className="mt-4 h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chart}>
                <CartesianGrid stroke="#e6ece7" vertical={false} />
                <XAxis dataKey="name" />
                <YAxis domain={[0, 1]} tickFormatter={(v) => `${Math.round(Number(v) * 100)}%`} />
                <Tooltip formatter={(v) => pct(Number(v), 1)} />
                <Bar dataKey="value" fill="#1f6b4a" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="mt-6">
          <h2 className="font-display text-2xl">Time and last run</h2>
          <p className="mt-2 text-sm">Last pipeline status: {run.data?.status ?? "Unavailable"}.</p>
          <p className="mt-1 text-sm">Quick pattern update: {num(jnum(runtime, "incremental_prototype_fit_measured_s"), 3)} seconds.</p>
          <p className="mt-1 text-sm">Full head retrain: {num(jnum(runtime, "full_heads_retrain_measured_s"), 3)} seconds.</p>
        </Card>

        <ScientistDetails>
          <p>Adaption tool enabled: {String((adaption.data as { enabled?: boolean } | undefined)?.enabled ?? "unavailable")}.</p>
          <p>Held-out recording evaluation is reported by the API with three recording-disjoint splits.</p>
          <pre className="overflow-x-auto whitespace-pre-wrap text-xs">{JSON.stringify(nested(ba.data, "held_out_recording_eval") ?? {}, null, 2)}</pre>
        </ScientistDetails>
      </QueryGate>
    </div>
  );
}
