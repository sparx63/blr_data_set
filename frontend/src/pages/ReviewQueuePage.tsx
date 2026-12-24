import { useState } from "react";
import { exportReviews, useReviewQueueQuery } from "../api/queries";
import { ObservationDrawer } from "../components/ObservationDrawer";
import { PageHeader, QueryGate, StateBadge } from "../components/ui";
import { prettyName, siteName, when } from "../lib/format";

export function ReviewQueuePage() {
  const query = useReviewQueueQuery({ limit: 40, include_reviewed: true });
  const [openId, setOpenId] = useState<string | null>(null);

  return (
    <div>
      <PageHeader
        title="Reviews"
        lead="See recordings that are waiting, and recordings that already have a human note. Download the notes because the free server can forget them after a restart."
      />
      <div className="mb-4 flex flex-wrap gap-2">
        <button type="button" className="rounded-md bg-forest px-3 py-2 text-sm text-white" onClick={() => void exportReviews("csv")}>
          Download reviews as a spreadsheet
        </button>
        <button type="button" className="rounded-md border border-line px-3 py-2 text-sm" onClick={() => void exportReviews("json")}>
          Download reviews as JSON
        </button>
      </div>
      <QueryGate
        isLoading={query.isLoading}
        error={query.error}
        isEmpty={(query.data?.items ?? []).length === 0}
        emptyMessage="No review items were returned."
        onRetry={() => void query.refetch()}
      >
        <ul className="space-y-3 md:hidden">
          {(query.data?.items ?? []).map((item) => (
            <li key={item.obs_id} className="rounded-xl border border-line bg-white p-4">
              <button type="button" className="break-all text-left font-medium text-forest hover:underline" onClick={() => setOpenId(item.obs_id)}>
                {item.obs_id}
              </button>
              <div className="mt-2">
                <StateBadge state={item.state} />
              </div>
              <p className="mt-2 text-sm text-muted">
                {siteName(item.site)} · {item.review_count ?? 0} reviews · {when(item.timestamp)}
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
                <th className="px-4 py-3 font-medium">Reviews</th>
                <th className="px-4 py-3 font-medium">When</th>
              </tr>
            </thead>
            <tbody>
              {(query.data?.items ?? []).map((item) => (
                <tr key={item.obs_id} className="border-b border-line last:border-0">
                  <td className="px-4 py-3">
                    <button type="button" className="font-medium text-forest hover:underline" onClick={() => setOpenId(item.obs_id)}>
                      {item.obs_id}
                    </button>
                  </td>
                  <td className="px-4 py-3">
                    <StateBadge state={item.state} />
                    <p className="mt-1 text-muted">{item.species ? prettyName(item.species) : "—"}</p>
                  </td>
                  <td className="px-4 py-3">{siteName(item.site)}</td>
                  <td className="px-4 py-3">{item.review_count ?? 0}</td>
                  <td className="px-4 py-3">{when(item.timestamp)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </QueryGate>
      {openId ? <ObservationDrawer obsId={openId} onClose={() => setOpenId(null)} /> : null}
    </div>
  );
}
