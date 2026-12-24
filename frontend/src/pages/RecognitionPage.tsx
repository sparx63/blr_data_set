import { useMemo, useState, type FormEvent } from "react";
import { useSearchParams } from "react-router-dom";
import { apiForm } from "../api/client";
import type { JsonObject, ObservationState } from "../api/types";
import { usePredictionsQuery } from "../api/queries";
import { ObservationDrawer } from "../components/ObservationDrawer";
import { PageHeader, PracticeBadge, QueryGate, SimulatedBadge, StateBadge } from "../components/ui";
import { isSimulatedId, pct, prettyName, siteName, when } from "../lib/format";
import { str } from "../lib/json";

const STATES: Array<ObservationState | ""> = ["", "known", "potential_unknown", "ambiguous", "noise"];

export function RecognitionPage() {
  const [params, setParams] = useSearchParams();
  const [openId, setOpenId] = useState<string | null>(null);
  const [uploadNote, setUploadNote] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const state = (params.get("state") as ObservationState | null) ?? "";
  const site = params.get("site") ?? "";
  const search = params.get("search") ?? "";
  const offset = Number(params.get("offset") ?? "0");
  const query = usePredictionsQuery({
    state: state || undefined,
    site: site || undefined,
    search: search || undefined,
    sort_by: "priority",
    limit: 20,
    offset,
  });

  const sites = useMemo(() => ["Avalanche", "Coonoor", "Mudumalai", "Ooty_Shola", "Pykara", "Sigur"], []);

  async function onUpload(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = e.currentTarget;
    const file = (form.elements.namedItem("file") as HTMLInputElement | null)?.files?.[0];
    if (!file) {
      setUploadNote("Choose a sound or photo file first.");
      return;
    }
    const body = new FormData();
    body.set("file", file);
    body.set("site", site || "Ooty_Shola");
    setUploading(true);
    setUploadNote(null);
    try {
      const result = await apiForm<JsonObject>("/api/analyze", body);
      const unavailable = str(result, "status") === "not available" || str(result, "detail")?.toLowerCase().includes("not available");
      if (unavailable || result.available === false) {
        setUploadNote("Checking a newly uploaded file is not available in this deployment. The recordings below were analysed earlier.");
      } else if (str(result, "obs_id")) {
        setOpenId(str(result, "obs_id"));
        setUploadNote("The uploaded file was checked. Opening the result.");
      } else {
        setUploadNote("The server accepted the file, but did not return a recording ID.");
      }
    } catch (err) {
      setUploadNote(err instanceof Error ? err.message : "The upload could not be checked.");
    } finally {
      setUploading(false);
    }
  }

  function update(next: Record<string, string>) {
    const copy = new URLSearchParams(params);
    for (const [k, v] of Object.entries(next)) {
      if (!v) copy.delete(k);
      else copy.set(k, v);
    }
    if (!("offset" in next)) copy.delete("offset");
    setParams(copy);
  }

  return (
    <div>
      <PageHeader
        title="Identifications"
        lead="Browse each recording and open it for photos, sounds, and a review. A closer look is a potential discovery, not a finished identification."
      />
      <form className="mb-6 rounded-xl border border-line bg-white p-4" onSubmit={(e) => void onUpload(e)}>
        <label className="block text-sm">
          Check a new sound or photo
          <input name="file" type="file" accept="audio/*,image/*" className="mt-2 block w-full text-sm" />
        </label>
        <button type="submit" className="mt-3 rounded-md border border-line px-3 py-2 text-sm" disabled={uploading}>
          {uploading ? "Checking…" : "Check this file"}
        </button>
        {uploadNote ? <p className="mt-2 text-sm text-muted">{uploadNote}</p> : null}
      </form>

      <form
        className="mb-6 grid gap-3 sm:grid-cols-3"
        onSubmit={(e) => {
          e.preventDefault();
          const form = new FormData(e.currentTarget);
          update({ search: String(form.get("search") ?? "") });
        }}
      >
        <label className="text-sm">
          Group
          <select className="mt-1 w-full rounded-md border border-line bg-white px-3 py-2" value={state} onChange={(e) => update({ state: e.target.value })}>
            {STATES.map((s) => (
              <option key={s || "all"} value={s}>
                {s === "" ? "All" : s === "known" ? "Known species" : s === "potential_unknown" ? "Needs a closer look" : s === "ambiguous" ? "Unclear" : "Not an animal"}
              </option>
            ))}
          </select>
        </label>
        <label className="text-sm">
          Place
          <select className="mt-1 w-full rounded-md border border-line bg-white px-3 py-2" value={site} onChange={(e) => update({ site: e.target.value })}>
            <option value="">All places</option>
            {sites.map((s) => (
              <option key={s} value={s}>
                {siteName(s)}
              </option>
            ))}
          </select>
        </label>
        <label className="text-sm">
          Search
          <input name="search" defaultValue={search} className="mt-1 w-full rounded-md border border-line px-3 py-2" placeholder="Name or ID" />
        </label>
      </form>

      <QueryGate
        isLoading={query.isLoading}
        error={query.error}
        isEmpty={query.data?.items.length === 0}
        emptyMessage="No recordings match these filters."
        onRetry={() => void query.refetch()}
      >
        <p className="mb-3 text-sm text-muted">{query.data?.total ?? 0} recordings</p>
        <ul className="space-y-3 md:hidden">
          {query.data?.items.map((item) => (
            <li key={item.obs_id} className="rounded-xl border border-line bg-white p-4">
              <button type="button" className="break-all text-left font-medium text-forest hover:underline" onClick={() => setOpenId(item.obs_id)}>
                {item.obs_id}
              </button>
              <div className="mt-2 flex flex-wrap gap-2">
                <StateBadge state={item.state} />
                {item.site_is_proxy ? <PracticeBadge /> : null}
                {isSimulatedId(item.obs_id, item.pair_note) ? <SimulatedBadge /> : null}
              </div>
              <p className="mt-2 text-sm text-muted">
                {item.species ? prettyName(item.species) : item.state === "potential_unknown" ? "Potential discovery" : "No species name"} · {siteName(item.site)} · {when(item.timestamp)} · {pct(item.confidence, 0)} sure
              </p>
            </li>
          ))}
        </ul>
        <div className="hidden overflow-x-auto rounded-xl border border-line bg-white md:block">
          <table className="min-w-full text-left text-sm">
            <thead className="border-b border-line bg-paper text-muted">
              <tr>
                <th className="px-4 py-3 font-medium">Recording</th>
                <th className="px-4 py-3 font-medium">Reading</th>
                <th className="px-4 py-3 font-medium">Place</th>
                <th className="px-4 py-3 font-medium">When</th>
                <th className="px-4 py-3 font-medium">Sure</th>
              </tr>
            </thead>
            <tbody>
              {query.data?.items.map((item) => (
                <tr key={item.obs_id} className="border-b border-line last:border-0">
                  <td className="px-4 py-3">
                    <button type="button" className="text-left font-medium text-forest underline-offset-2 hover:underline" onClick={() => setOpenId(item.obs_id)}>
                      {item.obs_id}
                    </button>
                    <div className="mt-1 flex flex-wrap gap-1">
                      {item.site_is_proxy ? <PracticeBadge /> : null}
                      {isSimulatedId(item.obs_id, item.pair_note) ? <SimulatedBadge /> : null}
                    </div>
                  </td>
                  <td className="px-4 py-3">
                    <StateBadge state={item.state} />
                    <p className="mt-1 text-muted">{item.species ? prettyName(item.species) : item.state === "potential_unknown" ? "Potential discovery" : "—"}</p>
                  </td>
                  <td className="px-4 py-3">{siteName(item.site)}</td>
                  <td className="px-4 py-3">{when(item.timestamp)}</td>
                  <td className="px-4 py-3">{pct(item.confidence, 0)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="mt-4 flex gap-2">
          <button
            type="button"
            className="rounded-md border border-line px-3 py-2 text-sm disabled:opacity-50"
            disabled={offset <= 0}
            onClick={() => update({ offset: String(Math.max(0, offset - 20)) })}
          >
            Previous
          </button>
          <button
            type="button"
            className="rounded-md border border-line px-3 py-2 text-sm disabled:opacity-50"
            disabled={!query.data || offset + 20 >= query.data.total}
            onClick={() => update({ offset: String(offset + 20) })}
          >
            Next
          </button>
        </div>
      </QueryGate>
      {openId ? <ObservationDrawer obsId={openId} onClose={() => setOpenId(null)} /> : null}
    </div>
  );
}
