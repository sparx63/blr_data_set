import { useState } from "react";
import { usePredictionsQuery } from "../api/queries";
import { CameraFrame } from "../components/Media";
import { ObservationDrawer } from "../components/ObservationDrawer";
import { PageHeader, QueryGate, StateBadge } from "../components/ui";
import { detectorLabel, num, prettyName, siteName } from "../lib/format";

export function CameraPage() {
  const query = usePredictionsQuery({ modality: "image", limit: 12, offset: 0, sort_by: "priority" });
  const [openId, setOpenId] = useState<string | null>(null);

  return (
    <div>
      <PageHeader
        title="Camera photos"
        lead="Look through camera-trap pictures. A box marks where the detector thinks an animal, person, or vehicle is. Dark or empty night frames can be unreliable."
      />
      <QueryGate
        isLoading={query.isLoading}
        error={query.error}
        isEmpty={query.data?.items.length === 0}
        emptyMessage="No camera photos were returned."
        onRetry={() => void query.refetch()}
      >
        <div className="grid gap-5 md:grid-cols-2">
          {query.data?.items.map((item) => {
            const image = item.image;
            const nightEmpty = image && image.detector_category === "empty" && image.brightness < 0.25;
            return (
              <article key={item.obs_id} className="rounded-xl border border-line bg-white p-4 shadow-card">
                <div className="mb-3 flex items-start justify-between gap-2">
                    <button type="button" className="break-all text-left font-medium text-forest hover:underline" onClick={() => setOpenId(item.obs_id)}>
                    {item.obs_id}
                  </button>
                  <StateBadge state={item.state} />
                </div>
                <CameraFrame obsId={item.obs_id} bbox={image?.bbox_xywh_norm} />
                <p className="mt-3 text-sm">
                  {siteName(item.site)} · {item.species ? prettyName(item.species) : "No species name"}
                </p>
                {image ? (
                  <p className="mt-1 text-sm text-muted">
                    Looks like: {detectorLabel(image.detector_category)} · photo sharpness {num(image.blur_var, 0)} · brightness {num(image.brightness, 2)}
                  </p>
                ) : (
                  <p className="mt-1 text-sm text-muted">Photo details are unavailable.</p>
                )}
                {nightEmpty ? <p className="mt-2 text-sm text-amber-900">This dark empty frame is treated as untrusted.</p> : null}
              </article>
            );
          })}
        </div>
      </QueryGate>
      {openId ? <ObservationDrawer obsId={openId} onClose={() => setOpenId(null)} /> : null}
    </div>
  );
}
