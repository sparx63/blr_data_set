import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { apiDownload, apiGet, apiSend, qs } from "./client";
import type {
  AttributionResponse,
  AuditResponse,
  ClustersResponse,
  EventsForObs,
  EventsSummary,
  GhostPsiPage,
  GhostTrendsResponse,
  HabitatSitesResponse,
  HealthResponse,
  JsonObject,
  MediaStatus,
  MetricsResponse,
  ObservationHistoryResponse,
  ObservationPrediction,
  ObservationState,
  PipelineStatusResponse,
  PredictionsPage,
  RegistryResponse,
  ReportJson,
  ReviewQueueResponse,
  ReviewRequest,
  ReviewResponse,
  SpeakRequest,
  SpeakResponse,
  SpectrogramJson,
  UmapPoint,
  WhatIfResponse,
} from "./types";

export function useHealthQuery(enabled = true) {
  return useQuery({
    queryKey: ["health"],
    queryFn: () => apiGet<HealthResponse>("/api/health"),
    enabled,
    staleTime: 30_000,
  });
}

export function useMetricsQuery() {
  return useQuery({
    queryKey: ["metrics"],
    queryFn: () => apiGet<MetricsResponse>("/api/metrics"),
  });
}

export interface PredictionFilters {
  state?: ObservationState | "";
  site?: string;
  modality?: "audio" | "image" | "both" | "";
  cluster_id?: string;
  search?: string;
  sort_by?: "priority" | "confidence" | "timestamp";
  limit?: number;
  offset?: number;
}

export function usePredictionsQuery(filters: PredictionFilters) {
  return useQuery({
    queryKey: ["predictions", filters],
    queryFn: () => apiGet<PredictionsPage>(`/api/predictions${qs({ ...filters })}`),
  });
}

export function usePredictionQuery(obsId: string | null) {
  return useQuery({
    queryKey: ["prediction", obsId],
    queryFn: () => apiGet<ObservationPrediction>(`/api/predictions/${obsId}`),
    enabled: Boolean(obsId),
  });
}

export function useWhatIfQuery(obsId: string | null, drop: "audio" | "image" | null) {
  return useQuery({
    queryKey: ["whatif", obsId, drop],
    queryFn: () => apiGet<WhatIfResponse>(`/api/whatif/${obsId}${qs({ drop })}`),
    enabled: Boolean(obsId && drop),
  });
}

export function useEventsQuery() {
  return useQuery({
    queryKey: ["events"],
    queryFn: () => apiGet<EventsSummary>("/api/events?include_simulated=true"),
  });
}

export function useEventsForObsQuery(obsId: string | null) {
  return useQuery({
    queryKey: ["events", obsId],
    queryFn: () => apiGet<EventsForObs>(`/api/events${qs({ obs_id: obsId })}`),
    enabled: Boolean(obsId),
  });
}

export function useMediaStatusQuery(obsId: string | null) {
  return useQuery({
    queryKey: ["media-status", obsId],
    queryFn: () => apiGet<MediaStatus>(`/api/media/status/${obsId}`),
    enabled: Boolean(obsId),
  });
}

export function useSpectrogramJsonQuery(obsId: string | null, enabled: boolean) {
  return useQuery({
    queryKey: ["spectrogram-json", obsId],
    queryFn: () => apiGet<SpectrogramJson>(`/api/media/spectrogram_json/${obsId}.json`),
    enabled: Boolean(obsId) && enabled,
  });
}

export function useUmapQuery(modality?: "audio" | "image") {
  return useQuery({
    queryKey: ["umap", modality ?? "all"],
    queryFn: () => apiGet<UmapPoint[]>(`/api/umap${qs({ modality_space: modality })}`),
  });
}

export function useClustersQuery() {
  return useQuery({
    queryKey: ["clusters"],
    queryFn: () => apiGet<ClustersResponse>("/api/clusters"),
  });
}

export function useTwistQuery() {
  return useQuery({
    queryKey: ["twist-u1"],
    queryFn: () => apiGet<JsonObject>("/api/twist-u1"),
  });
}

export function useRegistryQuery() {
  return useQuery({
    queryKey: ["registry"],
    queryFn: () => apiGet<RegistryResponse>("/api/registry"),
  });
}

export function useUnknownProofQuery() {
  return useQuery({
    queryKey: ["unknown-proof"],
    queryFn: () => apiGet<JsonObject>("/api/unknown-proof"),
  });
}

export function useBeforeAfterQuery() {
  return useQuery({
    queryKey: ["before-after"],
    queryFn: () => apiGet<JsonObject>("/api/before-after"),
  });
}

export function useAdaptionQuery() {
  return useQuery({
    queryKey: ["adaption"],
    queryFn: () => apiGet<JsonObject>("/api/adaption"),
  });
}

export function useRunStatusQuery() {
  return useQuery({
    queryKey: ["run-status"],
    queryFn: () => apiGet<PipelineStatusResponse>("/api/run/status"),
  });
}

export function useXcOpenSetQuery() {
  return useQuery({
    queryKey: ["xc-openset"],
    queryFn: () => apiGet<JsonObject>("/api/xc-openset"),
  });
}

export function useHabitatQuery() {
  return useQuery({
    queryKey: ["habitat"],
    queryFn: () => apiGet<HabitatSitesResponse>("/api/habitat/sites"),
  });
}

export function useReviewQueueQuery(opts: {
  limit?: number;
  offset?: number;
  include_reviewed?: boolean;
  state?: ObservationState | "";
}) {
  return useQuery({
    queryKey: ["review-queue", opts],
    queryFn: () => apiGet<ReviewQueueResponse>(`/api/review/queue${qs({ ...opts })}`),
  });
}

export function useHistoryQuery(obsId: string | null) {
  return useQuery({
    queryKey: ["history", obsId],
    queryFn: () => apiGet<ObservationHistoryResponse>(`/api/observations/${obsId}/history`),
    enabled: Boolean(obsId),
  });
}

export function useReportQuery() {
  return useQuery({
    queryKey: ["report"],
    queryFn: () => apiGet<ReportJson>("/api/report?format=json"),
  });
}

export function useAuditQuery() {
  return useQuery({
    queryKey: ["audit"],
    queryFn: () => apiGet<AuditResponse>("/api/audit"),
  });
}

export function useAttributionQuery() {
  return useQuery({
    queryKey: ["attribution"],
    queryFn: () => apiGet<AttributionResponse>("/api/media/attribution"),
  });
}

export function useGhostSummaryQuery() {
  return useQuery({
    queryKey: ["ghost-summary"],
    queryFn: () => apiGet<JsonObject>("/api/ghost/summary"),
  });
}

export function useGhostAuditQuery() {
  return useQuery({
    queryKey: ["ghost-audit"],
    queryFn: () => apiGet<JsonObject>("/api/ghost/audit"),
  });
}

export function useGhostCalQuery() {
  return useQuery({
    queryKey: ["ghost-cal"],
    queryFn: () => apiGet<JsonObject>("/api/ghost/cal-validation"),
  });
}

export function useGhostDetectionQuery() {
  return useQuery({
    queryKey: ["ghost-detection"],
    queryFn: () => apiGet<JsonObject>("/api/ghost/detection-model"),
  });
}

export function useGhostSitesQuery(opts: Record<string, string | number | undefined>) {
  return useQuery({
    queryKey: ["ghost-sites", opts],
    queryFn: () => apiGet<GhostPsiPage>(`/api/ghost/sites${qs(opts)}`),
  });
}

export function useGhostTrendsQuery(opts: Record<string, string | number | boolean | undefined>) {
  return useQuery({
    queryKey: ["ghost-trends", opts],
    queryFn: () => apiGet<GhostTrendsResponse>(`/api/ghost/trends${qs(opts)}`),
  });
}

export function useGhostOptimizerQuery() {
  return useQuery({
    queryKey: ["ghost-optimizer"],
    queryFn: () => apiGet<JsonObject>("/api/ghost/optimizer"),
  });
}

export function useReviewMutation() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: ({ obsId, body }: { obsId: string; body: ReviewRequest }) =>
      apiSend<ReviewResponse>(`/api/observations/${obsId}/review`, body),
    onSuccess: (_data, vars) => {
      void client.invalidateQueries({ queryKey: ["prediction", vars.obsId] });
      void client.invalidateQueries({ queryKey: ["history", vars.obsId] });
      void client.invalidateQueries({ queryKey: ["review-queue"] });
      void client.invalidateQueries({ queryKey: ["predictions"] });
    },
  });
}

export function useSpeakMutation() {
  return useMutation({
    mutationFn: (body: SpeakRequest) => apiSend<SpeakResponse>("/api/speak", body),
  });
}

export async function exportReviews(format: "json" | "csv" = "json") {
  await apiDownload(`/api/reviews/export?format=${format}`, `reviews.${format === "csv" ? "csv" : "json"}`);
}
