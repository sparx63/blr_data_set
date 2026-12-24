import { CartesianGrid, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from "recharts";
import { useHabitatQuery } from "../api/queries";
import { Card, PageHeader, PracticeBadge, QueryGate } from "../components/ui";
import { habitatName, num, siteName } from "../lib/format";

export function EcologyPage() {
  const query = useHabitatQuery();
  const sites = query.data?.sites ?? [];

  return (
    <div>
      <PageHeader
        title="Places"
        lead="These Nilgiris sites are described with height, habitat, and satellite greenness and temperature. Satellite habitat is context only and cannot detect animals."
      />
      <QueryGate
        isLoading={query.isLoading}
        error={query.error}
        isEmpty={sites.length === 0}
        emptyMessage="No sites were returned."
        onRetry={() => void query.refetch()}
      >
        <p className="mb-4 rounded-lg bg-white p-4 text-sm text-muted">
          Satellite habitat is context only. It cannot detect animals.
        </p>
        <Card>
          <h2 className="font-display text-2xl">Site map</h2>
          <div className="mt-4 h-72">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart>
                <CartesianGrid stroke="#e6ece7" />
                <XAxis dataKey="lon" type="number" name="Longitude" domain={["auto", "auto"]} />
                <YAxis dataKey="lat" type="number" name="Latitude" domain={["auto", "auto"]} />
                <Tooltip cursor={{ strokeDasharray: "3 3" }} />
                <Scatter data={sites} fill="#1f6b4a" />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </Card>
        <div className="mt-6 grid gap-4 md:grid-cols-2">
          {sites.map((site) => (
            <Card key={site.site}>
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="font-display text-xl">{siteName(site.site)}</h2>
                {site.site_is_proxy ? <PracticeBadge note="Practice place name." /> : null}
              </div>
              {site.site_label_note ? <p className="mt-2 text-sm text-muted">{site.site_label_note}</p> : null}
              <p className="mt-3 text-sm">
                {habitatName(site.habitat)} · {num(site.elevation_m, 0)} m
              </p>
              <p className="mt-1 text-sm text-muted">
                Temperature {num(site.lst_c, 1)} °C · greenness {num(site.ndvi, 2)}
                {site.evi !== null && site.evi !== undefined ? ` · plant cover ${num(site.evi, 2)}` : ""}
              </p>
            </Card>
          ))}
        </div>
      </QueryGate>
    </div>
  );
}
