import { useMemo, useState } from "react";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { useGhostSitesQuery, useGhostTrendsQuery } from "../../api/queries";
import { Card, PageHeader, QueryGate } from "../../components/ui";
import { num, trendLabel } from "../../lib/format";

export function GhostSitesPage() {
  const [siteId, setSiteId] = useState("SITE-002");
  const [speciesId, setSpeciesId] = useState("SP01");
  const [split, setSplit] = useState("CAL");
  const sites = useGhostSitesQuery({ site_id: siteId, species_id: speciesId, split, limit: 20 });
  const trends = useGhostTrendsQuery({ species_id: speciesId, split, limit: 200 });
  const siteTrends = (trends.data?.items ?? []).filter((item) => item.site_id === siteId);

  const chart = useMemo(
    () =>
      (sites.data?.items ?? [])
        .slice()
        .sort((a, b) => a.wave.localeCompare(b.wave))
        .map((item) => ({
          wave: item.wave,
          chance: item.psi,
          low: item.psi_low,
          high: item.psi_high,
          raw: item.raw_detection_rate,
        })),
    [sites.data],
  );

  return (
    <div>
      <PageHeader
        title="Sites"
        lead="Follow one site and animal code across survey waves. The low and high lines show the uncertainty range. These are model estimates."
      />
      <p className="mb-4 text-sm text-muted">{sites.data?.epistemic_note}</p>
      <div className="mb-4 grid gap-3 sm:grid-cols-3">
        <label className="text-sm">
          Site
          <input className="mt-1 w-full rounded-md border border-line px-3 py-2" value={siteId} onChange={(e) => setSiteId(e.target.value)} />
        </label>
        <label className="text-sm">
          Animal code
          <input className="mt-1 w-full rounded-md border border-line px-3 py-2" value={speciesId} onChange={(e) => setSpeciesId(e.target.value)} />
        </label>
        <label className="text-sm">
          Which sites
          <select className="mt-1 w-full rounded-md border border-line bg-white px-3 py-2" value={split} onChange={(e) => setSplit(e.target.value)}>
            <option value="CAL">Check sites</option>
            <option value="BLIND">Hidden sites</option>
          </select>
        </label>
      </div>
      <QueryGate
        isLoading={sites.isLoading}
        error={sites.error}
        isEmpty={(sites.data?.items ?? []).length === 0}
        emptyMessage="No site rows were returned for this choice."
        onRetry={() => void sites.refetch()}
      >
        <Card>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chart}>
                <CartesianGrid stroke="#e6ece7" />
                <XAxis dataKey="wave" />
                <YAxis domain={[0, 1]} />
                <Tooltip />
                <Line type="monotone" dataKey="chance" name="Estimated presence" stroke="#1f6b4a" />
                <Line type="monotone" dataKey="low" name="Low" stroke="#94a3b8" />
                <Line type="monotone" dataKey="high" name="High" stroke="#94a3b8" />
                <Line type="monotone" dataKey="raw" name="Raw detections" stroke="#D97706" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
        <ul className="mt-4 space-y-2 text-sm">
          {(sites.data?.items ?? []).map((item) => (
            <li key={`${item.wave}-${item.species_id}`} className="rounded-lg border border-line bg-white p-3">
              {item.wave}: estimated presence {num(item.psi, 3)} ({num(item.psi_low, 3)} to {num(item.psi_high, 3)}) · surveys {item.n_usable_surveys} · effort {num(item.total_effort, 2)}
              {item.any_habitat_imputed ? " · some habitat values were filled in" : ""}
            </li>
          ))}
        </ul>
        <p className="mt-4 text-sm text-muted">
          Trend rows for this site and animal: {siteTrends.length}
          {siteTrends[0] ? ` · ${trendLabel(siteTrends[0].trend_class)}` : ""}
        </p>
      </QueryGate>
    </div>
  );
}
