import { CartesianGrid, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from "recharts";
import { useClustersQuery, useTwistQuery, useUmapQuery } from "../api/queries";
import { Card, LowNBadge, PageHeader, QueryGate, ScientistDetails, SimulatedBadge } from "../components/ui";
import { arr, nested, num as jnum } from "../lib/json";
import { num, pct, prettyName } from "../lib/format";

export function DiscoveryPage() {
  const audio = useUmapQuery("audio");
  const image = useUmapQuery("image");
  const clusters = useClustersQuery();
  const twist = useTwistQuery();
  const real = nested(twist.data, "real_novel_wildlife");

  return (
    <div>
      <PageHeader
        title="Discovery"
        lead="Recordings that need a closer look are grouped by similarity. Sound groups and photo groups are shown separately. A group is a potential discovery awaiting expert review."
      />
      <QueryGate
        isLoading={audio.isLoading || image.isLoading || clusters.isLoading}
        error={audio.error || image.error || clusters.error}
        onRetry={() => {
          void audio.refetch();
          void image.refetch();
          void clusters.refetch();
        }}
      >
        <div className="grid gap-6 lg:grid-cols-2">
          <Plot title="Sound patterns" points={audio.data ?? []} empty="No sound points were returned." />
          <Plot title="Photo patterns" points={image.data ?? []} empty="No photo points were returned." />
        </div>

        <h2 className="mt-10 font-display text-2xl">Groups</h2>
        {(clusters.data?.clusters ?? []).length === 0 ? <p className="mt-3 text-muted">No groups were returned.</p> : null}
        <div className="mt-4 grid gap-4 md:grid-cols-2">
          {(clusters.data?.clusters ?? []).map((c) => (
            <Card key={c.cluster_id}>
              <p className="text-sm text-muted">{c.modality_space === "audio" ? "Sound group" : "Photo group"}</p>
              <h3 className="mt-1 font-display text-xl">{c.cluster_id}</h3>
              <p className="mt-2 text-sm">
                {c.size} recordings
                {c.nearest_known_species ? ` · nearest known: ${prettyName(c.nearest_known_species)}` : ""}
              </p>
              <p className="mt-1 text-sm text-muted">
                How alike the members are: {num(c.coherence)} · how stable the group is: {num(c.stability_ari)}
              </p>
              {c.artefact_flag ? <p className="mt-2 text-sm text-amber-900">This group may be a recording artefact.</p> : null}
              {(c.reasons ?? []).length > 0 ? <p className="mt-1 text-sm text-muted">{(c.reasons ?? []).join("; ")}</p> : null}
              <p className="mt-2 text-sm">Places: {c.top_sites?.map((s) => s.replaceAll("_", " ")).join(", ") || "Unavailable"}</p>
              {c.size < 30 ? <div className="mt-2"><LowNBadge n={c.size} flagged /></div> : null}
            </Card>
          ))}
        </div>

        <Card className="mt-8">
          <h2 className="font-display text-2xl">Real wildlife sound check</h2>
          {twist.isLoading ? <p className="mt-2 text-muted">Loading…</p> : null}
          {twist.error ? <p className="mt-2 text-muted">This check is unavailable.</p> : null}
          {real ? (
            <div className="mt-3 space-y-2">
              <p>
                Of {jnum(real, "n") ?? "an unknown number of"} real bird recordings that were not in training,{" "}
                {pct(jnum(real, "flagged_potential_unknown_rate"), 0)} were marked for a closer look.
              </p>
              <LowNBadge n={jnum(real, "n")} flagged={(jnum(real, "n") ?? 99) < 30} />
            </div>
          ) : (
            <p className="mt-2 text-muted">Real novel wildlife results are unavailable.</p>
          )}
          {nested(twist.data, "simulated_degradation_vs_snr") ? (
            <p className="mt-3">
              <SimulatedBadge note="Noise tests on altered clips." />
            </p>
          ) : null}
        </Card>

        <ScientistDetails>
          <p>Sound associations and photo associations are reported separately by the API.</p>
          <pre className="overflow-x-auto whitespace-pre-wrap text-xs">{JSON.stringify(clusters.data?.associations ?? {}, null, 2)}</pre>
          <p>Attribution records: {arr(twist.data, "real_xeno_canto_attribution")?.length ?? "unavailable"}.</p>
        </ScientistDetails>
      </QueryGate>
    </div>
  );
}

function Plot({ title, points, empty }: { title: string; points: Array<{ x: number; y: number; obs_id: string; cluster_id?: string | null }>; empty: string }) {
  return (
    <Card>
      <h2 className="font-display text-2xl">{title}</h2>
      {points.length === 0 ? (
        <p className="mt-4 text-muted">{empty}</p>
      ) : (
        <div className="mt-4 h-72">
          <ResponsiveContainer width="100%" height="100%">
            <ScatterChart>
              <CartesianGrid stroke="#e6ece7" />
              <XAxis dataKey="x" type="number" name="x" tick={{ fontSize: 12 }} />
              <YAxis dataKey="y" type="number" name="y" tick={{ fontSize: 12 }} />
              <Tooltip cursor={{ strokeDasharray: "3 3" }} />
              <Scatter data={points} fill="#1f6b4a" />
            </ScatterChart>
          </ResponsiveContainer>
        </div>
      )}
    </Card>
  );
}
