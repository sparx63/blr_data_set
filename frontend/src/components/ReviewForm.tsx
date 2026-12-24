import { useState, type FormEvent } from "react";
import { useReviewMutation } from "../api/queries";
import type { ReviewRequest } from "../api/types";
import { reviewActionLabel } from "../lib/format";

const ACTIONS: ReviewRequest["action"][] = [
  "confirm",
  "reject",
  "correct_species",
  "mark_uncertain",
  "annotate_event_interval",
  "review_cluster",
];

export function ReviewForm({ obsId, clusterId }: { obsId: string; clusterId?: string | null }) {
  const mutation = useReviewMutation();
  const [action, setAction] = useState<NonNullable<ReviewRequest["action"]>>("confirm");
  const [reviewer, setReviewer] = useState("visitor");
  const [reason, setReason] = useState("");
  const [species, setSpecies] = useState("");
  const [start, setStart] = useState("0");
  const [end, setEnd] = useState("1");
  const [label, setLabel] = useState("");
  const [verdict, setVerdict] = useState<NonNullable<ReviewRequest["cluster_verdict"]>>("confirm_candidate");

  function onSubmit(e: FormEvent) {
    e.preventDefault();
    const body: ReviewRequest = {
      action,
      reviewer: reviewer.trim() || "visitor",
      reason: reason.trim() || null,
    };
    if (action === "correct_species") body.corrected_species = species.trim() || null;
    if (action === "annotate_event_interval") {
      body.event_interval = {
        start_s: Number(start),
        end_s: Number(end),
        label: label.trim() || "marked interval",
      };
    }
    if (action === "review_cluster") {
      body.cluster_id = clusterId ?? null;
      body.cluster_verdict = verdict;
    }
    mutation.mutate({ obsId, body });
  }

  return (
    <form className="space-y-3" onSubmit={onSubmit}>
      <p className="text-sm text-muted">
        Your note is stored separately from the original computer reading. Reviews on the free server can be lost if the server restarts, so download them when you finish.
      </p>
      <label className="block text-sm">
        What do you want to do?
        <select
          className="mt-1 w-full rounded-md border border-line bg-white px-3 py-2"
          value={action}
          onChange={(e) => setAction(e.target.value as NonNullable<ReviewRequest["action"]>)}
        >
          {ACTIONS.map((item) => (
            <option key={item ?? "none"} value={item ?? ""}>
              {reviewActionLabel(item ?? "")}
            </option>
          ))}
        </select>
      </label>
      <label className="block text-sm">
        Your name
        <input
          className="mt-1 w-full rounded-md border border-line px-3 py-2"
          value={reviewer}
          onChange={(e) => setReviewer(e.target.value)}
          maxLength={80}
        />
      </label>
      {action === "correct_species" ? (
        <label className="block text-sm">
          Correct species name
          <input
            className="mt-1 w-full rounded-md border border-line px-3 py-2"
            value={species}
            onChange={(e) => setSpecies(e.target.value)}
            required
          />
        </label>
      ) : null}
      {action === "annotate_event_interval" ? (
        <div className="grid gap-3 sm:grid-cols-3">
          <label className="block text-sm">
            Start (seconds)
            <input className="mt-1 w-full rounded-md border border-line px-3 py-2" value={start} onChange={(e) => setStart(e.target.value)} />
          </label>
          <label className="block text-sm">
            End (seconds)
            <input className="mt-1 w-full rounded-md border border-line px-3 py-2" value={end} onChange={(e) => setEnd(e.target.value)} />
          </label>
          <label className="block text-sm">
            What you heard
            <input className="mt-1 w-full rounded-md border border-line px-3 py-2" value={label} onChange={(e) => setLabel(e.target.value)} />
          </label>
        </div>
      ) : null}
      {action === "review_cluster" ? (
        <label className="block text-sm">
          Group decision
          <select
            className="mt-1 w-full rounded-md border border-line bg-white px-3 py-2"
            value={verdict}
            onChange={(e) => setVerdict(e.target.value as NonNullable<ReviewRequest["cluster_verdict"]>)}
          >
            <option value="confirm_candidate">Keep as a potential discovery group</option>
            <option value="mark_artefact">This looks like a recording artefact</option>
            <option value="merge">Should be merged with another group</option>
            <option value="split">Should be split</option>
          </select>
        </label>
      ) : null}
      <label className="block text-sm">
        Note
        <textarea
          className="mt-1 w-full rounded-md border border-line px-3 py-2"
          rows={3}
          value={reason}
          onChange={(e) => setReason(e.target.value)}
        />
      </label>
      <button
        type="submit"
        className="rounded-md bg-forest px-4 py-2 text-sm font-medium text-white disabled:opacity-60"
        disabled={mutation.isPending}
      >
        {mutation.isPending ? "Saving…" : "Save review"}
      </button>
      {mutation.isError ? <p className="text-sm text-red-800">{mutation.error instanceof Error ? mutation.error.message : "Could not save review."}</p> : null}
      {mutation.isSuccess ? <p className="text-sm text-forest">Review saved.</p> : null}
    </form>
  );
}
