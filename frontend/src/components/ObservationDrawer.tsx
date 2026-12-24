import { useEffect, useState } from "react";
import { resolveUrl } from "../api/client";
import { useHistoryQuery, usePredictionQuery, useSpeakMutation, useWhatIfQuery } from "../api/queries";
import { STATE_LABEL, associationLabel, isSimulatedId, num, pct, prettyName, siteName, when } from "../lib/format";
import { AudioClip, CameraFrame, MediaImage } from "./Media";
import { ReviewForm } from "./ReviewForm";
import { ErrorBlock, Field, LoadingBlock, PracticeBadge, ScientistDetails, SimulatedBadge, StateBadge } from "./ui";

export function ObservationDrawer({ obsId, onClose }: { obsId: string; onClose: () => void }) {
  const query = usePredictionQuery(obsId);
  const history = useHistoryQuery(obsId);
  const speak = useSpeakMutation();
  const [drop, setDrop] = useState<"audio" | "image" | null>(null);
  const whatif = useWhatIfQuery(obsId, drop);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const rec = query.data;

  async function playSummary() {
    if (!rec) return;
    try {
      const result = await speak.mutateAsync({ obs_id: rec.obs_id, text: null });
      if (result.mode === "elevenlabs" && result.url) {
        const audio = new Audio(resolveUrl(result.url));
        await audio.play();
        return;
      }
      if (result.text && "speechSynthesis" in window) {
        window.speechSynthesis.cancel();
        window.speechSynthesis.speak(new SpeechSynthesisUtterance(result.text));
      }
    } catch {
      if (rec.explanation && "speechSynthesis" in window) {
        window.speechSynthesis.speak(new SpeechSynthesisUtterance(rec.explanation));
      }
    }
  }

  return (
    <div className="fixed inset-0 z-40 flex justify-end bg-ink/30" role="presentation" onClick={onClose}>
      <aside
        className="h-full w-full max-w-xl overflow-y-auto bg-white p-5 shadow-xl sm:p-6"
        role="dialog"
        aria-modal="true"
        aria-labelledby="drawer-title"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="mb-4 flex items-start justify-between gap-3">
          <div>
            <p className="text-sm text-muted">Observation</p>
            <h2 id="drawer-title" className="font-display text-2xl">
              {obsId}
            </h2>
          </div>
          <button type="button" className="rounded-md border border-line px-3 py-1.5 text-sm" onClick={onClose}>
            Close
          </button>
        </div>

        {query.isLoading ? <LoadingBlock /> : null}
        {query.error ? <ErrorBlock error={query.error} onRetry={() => void query.refetch()} /> : null}

        {rec ? (
          <div className="space-y-6">
            <div className="flex flex-wrap gap-2">
              <StateBadge state={rec.state} />
              {rec.site_is_proxy ? <PracticeBadge note="Site name is a practice label." /> : null}
              {isSimulatedId(rec.obs_id, rec.pair_note) ? <SimulatedBadge /> : null}
            </div>

            <p className="text-lg leading-relaxed">
              {rec.state === "known"
                ? `This looks like ${prettyName(rec.species)}.`
                : rec.state === "potential_unknown"
                  ? "This needs a closer look. It may be a potential discovery — an acoustic signature or visual pattern that still needs expert review."
                  : rec.state === "noise"
                    ? "This does not look like an animal."
                    : "The evidence is unclear."}
            </p>

            <dl className="grid grid-cols-2 gap-4">
              <Field label="Place" value={siteName(rec.site)} />
              <Field label="When" value={when(rec.timestamp)} />
              <Field label="How sure" value={pct(rec.confidence, 0)} />
              <Field label="Check first score" value={pct(rec.investigation_priority, 0)} />
            </dl>

            {rec.audio ? (
              <section>
                <h3 className="mb-2 font-medium">Sound</h3>
                <AudioClip obsId={rec.obs_id} />
                <div className="mt-3">
                  <MediaImage obsId={rec.obs_id} kind="spectrogram" alt={`Sound picture for ${rec.obs_id}`} />
                </div>
              </section>
            ) : null}

            {rec.image ? (
              <section>
                <h3 className="mb-2 font-medium">Photo</h3>
                <CameraFrame obsId={rec.obs_id} bbox={rec.image.bbox_xywh_norm} />
              </section>
            ) : null}

            {rec.fusion.conflict ? (
              <p className="rounded-lg bg-amber-50 p-3 text-sm text-amber-950">
                Sound and photo disagree about the same animal.
                {rec.fusion.conflict_detail ? ` ${rec.fusion.conflict_detail}` : ""}
              </p>
            ) : (
              <p className="text-sm text-muted">{associationLabel(rec.fusion.association_type)}</p>
            )}
            {rec.fusion.associated_taxa && rec.fusion.associated_taxa.length > 0 ? (
              <p className="text-sm">Animals mentioned: {rec.fusion.associated_taxa.map(prettyName).join(", ")}</p>
            ) : null}
            {rec.fusion.missing_optional_modality_note ? (
              <p className="text-sm text-muted">A second recording type was missing. The confidence score was not lowered because of that.</p>
            ) : null}

            <section>
              <h3 className="mb-2 font-medium">Habitat</h3>
              <p className="text-sm leading-relaxed text-muted">
                Satellite habitat is context only. It cannot detect animals.
              </p>
              {rec.habitat.note ? <p className="mt-2 text-sm text-muted">{rec.habitat.note}</p> : null}
              <p className="mt-2 text-sm">
                {prettyName(rec.habitat.habitat)}, {num(rec.habitat.elevation_m, 0)} m.
              </p>
            </section>

            <div className="flex flex-wrap gap-2">
              <button type="button" className="rounded-md border border-line px-3 py-2 text-sm" onClick={() => void playSummary()}>
                Hear a short summary
              </button>
              {rec.audio ? (
                <button type="button" className="rounded-md border border-line px-3 py-2 text-sm" onClick={() => setDrop("audio")}>
                  What if we ignore the sound?
                </button>
              ) : null}
              {rec.image ? (
                <button type="button" className="rounded-md border border-line px-3 py-2 text-sm" onClick={() => setDrop("image")}>
                  What if we ignore the photo?
                </button>
              ) : null}
            </div>
            {whatif.data ? (
              <p className="rounded-lg bg-paper p-3 text-sm">
                Without that recording, the reading would be {STATE_LABEL[whatif.data.state] ?? whatif.data.state}
                {whatif.data.species ? ` (${prettyName(whatif.data.species)})` : ""}. {whatif.data.note}
              </p>
            ) : null}

            <section>
              <h3 className="mb-2 font-medium">Your review</h3>
              <ReviewForm obsId={rec.obs_id} clusterId={rec.cluster_id} />
            </section>

            <ScientistDetails>
              <p>{rec.explanation}</p>
              {rec.site_label_note ? <p>{rec.site_label_note}</p> : null}
              {rec.pair_note ? <p>Pair note: {rec.pair_note}</p> : null}
              {rec.evidence?.map((item, i) => (
                <p key={`${item.kind}-${i}`}>{item.summary}</p>
              ))}
              {rec.priority_breakdown ? (
                <ul className="list-disc pl-5">
                  <li>Unusualness: {num(rec.priority_breakdown.novelty_term)}</li>
                  <li>Group support: {num(rec.priority_breakdown.cluster_support_term)}</li>
                  <li>Quality: {num(rec.priority_breakdown.quality_term)}</li>
                  <li>Place mismatch: {num(rec.priority_breakdown.eco_anomaly_term)}</li>
                  <li>Agreement: {num(rec.priority_breakdown.agreement_term)}</li>
                  <li>Rarity: {num(rec.priority_breakdown.rarity_term)}</li>
                </ul>
              ) : (
                <p>Priority details are unavailable.</p>
              )}
              {history.data ? (
                <p>
                  Original computer reading is kept unchanged
                  {history.data.ai_output_mutated === false ? " (ai_output_mutated: false)" : ""}. Reviews:{" "}
                  {history.data.human_reviews?.length ?? 0}. Rechecks: {history.data.reassessments?.length ?? 0}.
                </p>
              ) : null}
            </ScientistDetails>
          </div>
        ) : null}
      </aside>
    </div>
  );
}
