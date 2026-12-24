import { useState } from "react";
import { useGhostTrendsQuery } from "../../api/queries";
import { PageHeader, QueryGate } from "../../components/ui";
import { num, trendLabel } from "../../lib/format";

export function GhostTrendsPage() {
  const [split, setSplit] = useState("BLIND");
  const [trend, setTrend] = useState("");
  const query = useGhostTrendsQuery({ split, trend_class: trend || undefined, limit: 25, offset: 0 });

  return (
    <div>
      <PageHeader
        title="Trends"
        lead="Compare simple detection changes with the corrected occupancy change. Labels such as hidden decline are model estimates, not confirmed causes."
      />
      <p className="mb-4 text-sm text-muted">{query.data?.epistemic_note}</p>
      <div className="mb-4 grid gap-3 sm:grid-cols-2">
        <label className="text-sm">
          Which sites
          <select className="mt-1 w-full rounded-md border border-line bg-white px-3 py-2" value={split} onChange={(e) => setSplit(e.target.value)}>
            <option value="CAL">Check sites</option>
            <option value="BLIND">Hidden sites</option>
          </select>
        </label>
        <label className="text-sm">
          Trend group
          <select className="mt-1 w-full rounded-md border border-line bg-white px-3 py-2" value={trend} onChange={(e) => setTrend(e.target.value)}>
            <option value="">All</option>
            <option value="GENUINE_LOSS">Likely real decline</option>
            <option value="GHOST_DECLINE">Looks like a decline, may be a survey change</option>
            <option value="FALSE_INCREASE">Looks like an increase, may be false detections</option>
            <option value="STABLE">Little change</option>
            <option value="GENUINE_GAIN">Likely real increase</option>
          </select>
        </label>
      </div>
      <QueryGate
        isLoading={query.isLoading}
        error={query.error}
        isEmpty={(query.data?.items ?? []).length === 0}
        emptyMessage="No trend rows were returned."
        onRetry={() => void query.refetch()}
      >
        <ul className="space-y-3 md:hidden">
          {(query.data?.items ?? []).map((item) => (
            <li key={`${item.site_id}-${item.species_id}-${item.split}`} className="rounded-xl border border-line bg-white p-4">
              <p className="font-medium">
                {item.site_id} · {item.species_id}
              </p>
              <p className="mt-2 text-sm">{trendLabel(item.trend_class)}</p>
              <p className="mt-1 text-sm text-muted">
                Simple change {num(item.naive_delta, 3)} · corrected change {num(item.delta_psi, 3)} ({num(item.delta_psi_low, 2)} to{" "}
                {num(item.delta_psi_high, 2)})
              </p>
              {item.masked_by_false_positives ? <p className="mt-1 text-sm">May be hidden by false detections.</p> : null}
            </li>
          ))}
        </ul>
        <div className="hidden overflow-x-auto rounded-xl border border-line bg-white md:block">
          <table className="min-w-full text-left text-sm">
            <thead className="border-b border-line bg-paper text-muted">
              <tr>
                <th className="px-3 py-3 font-medium">Site</th>
                <th className="px-3 py-3 font-medium">Animal code</th>
                <th className="px-3 py-3 font-medium">Simple change</th>
                <th className="px-3 py-3 font-medium">Corrected change</th>
                <th className="px-3 py-3 font-medium">Reading</th>
              </tr>
            </thead>
            <tbody>
              {(query.data?.items ?? []).map((item) => (
                <tr key={`${item.site_id}-${item.species_id}-${item.split}`} className="border-b border-line last:border-0">
                  <td className="px-3 py-3">{item.site_id}</td>
                  <td className="px-3 py-3">{item.species_id}</td>
                  <td className="px-3 py-3">{num(item.naive_delta, 3)}</td>
                  <td className="px-3 py-3">
                    {num(item.delta_psi, 3)} ({num(item.delta_psi_low, 2)} to {num(item.delta_psi_high, 2)})
                  </td>
                  <td className="px-3 py-3">
                    {trendLabel(item.trend_class)}
                    {item.masked_by_false_positives ? " · may be hidden by false detections" : ""}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </QueryGate>
    </div>
  );
}
