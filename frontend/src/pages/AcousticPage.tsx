import { useMemo, useState } from "react";
import { useEventsForObsQuery, useEventsQuery, usePredictionsQuery } from "../api/queries";
import { AudioClip, MediaImage } from "../components/Media";
import { Card, LowNBadge, PageHeader, QueryGate, ScientistDetails, SimulatedBadge } from "../components/ui";
import { bool, num as jnum } from "../lib/json";
import { pct, prettyName } from "../lib/format";

export function AcousticPage() {
  const events = useEventsQuery();
  const audio = usePredictionsQuery({ modality: "audio", limit: 30, sort_by: "timestamp" });
  const [obsId, setObsId] = useState<string | null>(null);
  const selected = obsId ?? audio.data?.items[0]?.obs_id ?? null;
  const detail = useEventsForObsQuery(selected);
  const overlap = events.data?.overlap_eval;
  const examples = events.data?.simulated_overlap_examples ?? [];

  const timeline = detail.data?.events ?? [];
  const duration = useMemo(() => Math.max(1, ...timeline.map((e) => e.end_s), 5), [timeline]);

  return (
    <div>
      <PageHeader
        title="Sounds"
        lead="Listen to recordings and see when animal sounds were marked. Overlapping sounds are scored in short windows. The system does not claim to split mixed recordings apart."
      />
      <QueryGate isLoading={events.isLoading || audio.isLoading} error={events.error || audio.error} onRetry={() => { void events.refetch(); void audio.refetch(); }}>
        <div className="grid gap-4 sm:grid-cols-3">
          <Card>
            <p className="text-sm text-muted">Sound recordings checked</p>
            <p className="mt-2 font-display text-3xl">{events.data?.audio_observations_processed ?? "Unavailable"}</p>
          </Card>
          <Card>
            <p className="text-sm text-muted">Sound events found</p>
            <p className="mt-2 font-display text-3xl">{events.data?.total_events_detected ?? "Unavailable"}</p>
          </Card>
          <Card>
            <p className="text-sm text-muted">Overlap check</p>
            <p className="mt-2 text-lg">{overlap ? "Available" : "Unavailable"}</p>
            {bool(overlap, "low_n_indicative") ? <div className="mt-2"><LowNBadge n={jnum(overlap, "n_files")} flagged /></div> : null}
          </Card>
        </div>

        <Card className="mt-6">
          <label className="text-sm">
            Choose a recording
            <select
              className="mt-1 w-full rounded-md border border-line bg-white px-3 py-2"
              value={selected ?? ""}
              onChange={(e) => setObsId(e.target.value)}
            >
              {(audio.data?.items ?? []).map((item) => (
                <option key={item.obs_id} value={item.obs_id}>
                  {item.obs_id}
                </option>
              ))}
            </select>
          </label>
          {selected ? (
            <div className="mt-4 space-y-4">
              <AudioClip obsId={selected} />
              <MediaImage obsId={selected} kind="spectrogram" alt={`Sound picture for ${selected}`} />
              <div>
                <h2 className="font-medium">When sounds were marked</h2>
                {detail.isLoading ? <p className="text-sm text-muted">Loading events…</p> : null}
                {timeline.length === 0 && !detail.isLoading ? <p className="text-sm text-muted">No timed sound events were returned for this recording.</p> : null}
                <ul className="mt-3 space-y-2">
                  {timeline.map((ev) => (
                    <li key={ev.event_id}>
                      <div className="flex justify-between text-sm">
                        <span>{prettyName(ev.canonical_label)}</span>
                        <span>
                          {ev.start_s.toFixed(1)}–{ev.end_s.toFixed(1)}s · {pct(ev.confidence, 0)}
                        </span>
                      </div>
                      <div className="mt-1 h-2 rounded bg-stone-200">
                        <div
                          className="h-2 rounded bg-forest"
                          style={{ marginLeft: `${(ev.start_s / duration) * 100}%`, width: `${((ev.end_s - ev.start_s) / duration) * 100}%` }}
                        />
                      </div>
                    </li>
                  ))}
                </ul>
                <p className="mt-3 text-sm text-muted">Each short window can carry more than one sound. The system does not claim to split a mixed recording apart.</p>
                <p className="mt-1 text-sm text-muted">Scored via multi-label overlapping 3 s windows (no waveform separation claimed).</p>
              </div>
            </div>
          ) : (
            <p className="mt-4 text-muted">No sound recordings were returned.</p>
          )}
        </Card>

        <Card className="mt-6">
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="font-display text-2xl">Two-call overlap examples</h2>
            <SimulatedBadge note="These mixed clips were made for testing." />
          </div>
          {examples.length === 0 ? <p className="mt-3 text-muted">No simulated overlap examples were returned.</p> : null}
          <ul className="mt-4 space-y-3">
            {examples.map((ex, i) => (
              <li key={String(ex.obs_id ?? i)} className="rounded-lg border border-line p-3 text-sm">
                <p className="font-medium">{String(ex.obs_id ?? "Example")}</p>
                <p className="text-muted">Overlap found: {ex.overlap_detected === true ? "yes" : ex.overlap_detected === false ? "no" : "unavailable"}</p>
              </li>
            ))}
          </ul>
          {overlap ? (
            <p className="mt-4 text-sm text-muted">
              Interval precision {pct(jnum(overlap, "interval_precision"), 0)}, recall {pct(jnum(overlap, "interval_recall"), 0)}.
            </p>
          ) : null}
        </Card>

        <ScientistDetails>
          <p>Waveform separation claimed: {String(events.data?.waveform_separation_claimed ?? "unavailable")}.</p>
          <p>Overlap files: {jnum(overlap, "n_files") ?? "unavailable"}.</p>
        </ScientistDetails>
      </QueryGate>
    </div>
  );
}
