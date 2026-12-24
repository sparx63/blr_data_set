import { useState } from "react";
import { exportReviews, useReviewQueueQuery } from "../api/queries";
import { ObservationDrawer } from "../components/ObservationDrawer";
import { PageHeader, QueryGate, StateBadge } from "../components/ui";
import { pct, prettyName, siteName } from "../lib/format";

export function QueuePage() {
  const query = useReviewQueueQuery({ limit: 30, include_reviewed: false });
  const [openId, setOpenId] = useState<string | null>(null);

  return (
    <div>
      <PageHeader
        title="What to check"
        lead="These recordings are ranked so a person can look at the most important ones first. Opening a row lets you save a review."
      />
      <div className="mb-4 flex flex-wrap gap-2">
        <button type="button" className="rounded-md border border-line px-3 py-2 text-sm" onClick={() => void exportReviews("json")}>
          Download reviews
        </button>
      </div>
      <QueryGate
        isLoading={query.isLoading}
        error={query.error}
        isEmpty={(query.data?.items ?? []).length === 0}
        emptyMessage="Nothing is waiting for review."
        onRetry={() => void query.refetch()}
      >
        <p className="mb-3 text-sm text-muted">
          {query.data?.unreviewed_count ?? 0} still waiting · {query.data?.total_candidates ?? 0} candidates
        </p>
        <p className="mb-4 text-sm text-muted">{query.data?.ephemeral_storage_note}</p>
        <ul className="space-y-3">
          {(query.data?.items ?? []).map((item) => (
            <li key={item.obs_id} className="rounded-xl border border-line bg-white p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <button type="button" className="font-medium text-forest hover:underline" onClick={() => setOpenId(item.obs_id)}>
                  {item.obs_id}
                </button>
                <StateBadge state={item.state} />
              </div>
              <p className="mt-2 text-sm">
                {siteName(item.site)} · check-first score {pct(item.investigation_priority, 0)}
                {item.species ? ` · ${prettyName(item.species)}` : item.candidate ? ` · closest known ${prettyName(item.candidate)}` : ""}
              </p>
            </li>
          ))}
        </ul>
      </QueryGate>
      {openId ? <ObservationDrawer obsId={openId} onClose={() => setOpenId(null)} /> : null}
    </div>
  );
}