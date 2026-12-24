import { useRegistryQuery, useUnknownProofQuery } from "../api/queries";
import { Card, PageHeader, PracticeBadge, QueryGate, ScientistDetails } from "../components/ui";
import { nested, num as jnum } from "../lib/json";
import { num, pct, prettyName } from "../lib/format";

export function RegistryPage() {
  const registry = useRegistryQuery();
  const proof = useUnknownProofQuery();
  const audio = nested(nested(proof.data, "summary"), "audio_camera_free_proxy");
  const vision = nested(nested(proof.data, "summary"), "vision_camera_trap_only");

  return (
    <div>
      <PageHeader
        title="Potential discoveries"
        lead="These groups of similar recordings are kept on a watch list. A potential discovery is an acoustic signature or visual pattern awaiting expert review."
      />
      <QueryGate
        isLoading={registry.isLoading}
        error={registry.error}
        isEmpty={registry.data?.entries?.length === 0}
        emptyMessage="The watch list is empty."
        onRetry={() => void registry.refetch()}
      >
        <p className="mb-4 text-muted">
          {registry.data?.promoted_count ?? 0} groups kept for closer review · {registry.data?.candidate_count ?? 0} still candidates
        </p>
        <div className="grid gap-4">
          {(registry.data?.entries ?? []).map((entry) => (
            <Card key={entry.unknown_id ?? entry.cluster_id}>
              <p className="text-sm text-muted">{entry.status === "promoted" ? "Kept for closer review" : "Candidate group"}</p>
              <h2 className="mt-1 font-display text-2xl">{entry.unknown_id ?? "Unnamed group"}</h2>
              <p className="mt-2">Potential discovery — not a confirmed species.</p>
              <p className="mt-2 text-sm text-muted">{entry.discovery_note}</p>
              <dl className="mt-4 grid gap-3 sm:grid-cols-3 text-sm">
                <div>
                  <dt className="text-muted">How often it appeared</dt>
                  <dd>{entry.recurrence ?? "Unavailable"}</dd>
                </div>
                <div>
                  <dt className="text-muted">How similar the members are</dt>
                  <dd>{num(entry.coherence)}</dd>
                </div>
                <div>
                  <dt className="text-muted">Nearest known animal</dt>
                  <dd>{prettyName(entry.nearest_known_species)}</dd>
                </div>
              </dl>
            </Card>
          ))}
        </div>
      </QueryGate>

      <Card className="mt-8">
        <h2 className="font-display text-2xl">What happens if we hide some known animals</h2>
        <p className="mt-2 text-muted">
          In a test, some known animals were hidden from training. A forced guess always named a known animal and never flagged the hidden ones.
        </p>
        {proof.data && (proof.data as { proxy_data?: boolean }).proxy_data ? (
          <p className="mt-3">
            <PracticeBadge />
          </p>
        ) : null}
        {proof.isLoading ? <p className="mt-3 text-muted">Loading test…</p> : null}
        {proof.error ? <p className="mt-3 text-muted">This test is unavailable.</p> : null}
        <div className="mt-4 grid gap-4 md:grid-cols-2">
          <ProofCard title="Sound tests" block={audio} />
          <ProofCard title="Camera tests" block={vision} />
        </div>
      </Card>

      <ScientistDetails>
        <p>Forced-guess unknown accuracy, sound: {pct(jnum(audio, "forced_guess_unknown_accuracy"), 0)}.</p>
        <p>Promotion thresholds are listed by the API for scientists.</p>
        <pre className="overflow-x-auto whitespace-pre-wrap text-xs">{JSON.stringify(registry.data?.promotion_thresholds ?? {}, null, 2)}</pre>
      </ScientistDetails>
    </div>
  );
}

function ProofCard({ title, block }: { title: string; block: Record<string, unknown> | null }) {
  if (!block) return <p className="text-sm text-muted">{title}: unavailable.</p>;
  const auroc = nested(block, "auroc_fused");
  return (
    <div className="rounded-lg border border-line p-4">
      <h3 className="font-medium">{title}</h3>
      <p className="mt-2 text-sm">Runs: {jnum(block, "n_runs") ?? "Unavailable"}</p>
      <p className="text-sm">Ability to separate hidden animals: {num(jnum(auroc, "mean"), 3)}</p>
    </div>
  );
}
