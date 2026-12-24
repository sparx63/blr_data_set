import type { components } from "./schema";

export type HealthResponse = components["schemas"]["HealthResponse"];
export type MetricsResponse = components["schemas"]["MetricsResponse"];
export type PredictionsPage = components["schemas"]["PredictionsPage"];
export type ObservationPrediction = components["schemas"]["ObservationPrediction"];
export type ObservationState = ObservationPrediction["state"];
export type AudioDetail = components["schemas"]["AudioDetail"];
export type ImageDetail = components["schemas"]["ImageDetail"];
export type AudioEventInterval = components["schemas"]["AudioEventInterval"];
export type HabitatContext = components["schemas"]["HabitatContext"];
export type FusionDetail = components["schemas"]["FusionDetail"];
export type EvidenceItem = components["schemas"]["EvidenceItem"];
export type ClustersResponse = components["schemas"]["ClustersResponse"];
export type ClusterSummary = components["schemas"]["ClusterSummary"];
export type UmapPoint = components["schemas"]["UmapPoint"];
export type AuditResponse = components["schemas"]["AuditResponse"];
export type HabitatSitesResponse = components["schemas"]["HabitatSitesResponse"];
export type HabitatSiteInfo = components["schemas"]["HabitatSiteInfo"];
export type WhatIfResponse = components["schemas"]["WhatIfResponse"];
export type ReviewQueueResponse = components["schemas"]["ReviewQueueResponse"];
export type ReviewQueueItem = components["schemas"]["ReviewQueueItem"];
export type ReviewRequest = components["schemas"]["ReviewRequest"];
export type ReviewResponse = components["schemas"]["ReviewResponse"];
export type ObservationHistoryResponse = components["schemas"]["ObservationHistoryResponse"];
export type SpeakRequest = components["schemas"]["SpeakRequest"];
export type SpeakResponse = components["schemas"]["SpeakResponse"];
export type PipelineStatusResponse = components["schemas"]["PipelineStatusResponse"];
export type GhostPsiPage = components["schemas"]["GhostPsiPage"];
export type GhostPsiItem = components["schemas"]["GhostPsiItem"];
export type GhostTrendsResponse = components["schemas"]["GhostTrendsResponse"];
export type GhostTrendItem = components["schemas"]["GhostTrendItem"];
export type PriorityBreakdown = components["schemas"]["PriorityBreakdown"];

/**
 * OpenAPI marks these endpoints as generic objects. Types below list only
 * fields observed on the live API. Missing fields must render as unavailable.
 */
export type JsonObject = Record<string, unknown>;

export interface EventsSummary {
  available?: boolean;
  waveform_separation_claimed?: boolean;
  audio_observations_processed?: number;
  total_events_detected?: number;
  overlap_eval?: JsonObject;
  simulated_overlap_examples?: JsonObject[];
  by_obs_id?: Record<string, AudioEventInterval[]>;
}

export interface EventsForObs {
  obs_id?: string;
  waveform_separation_claimed?: boolean;
  events?: AudioEventInterval[];
}

export interface RegistryEntry {
  unknown_id?: string;
  cluster_id?: string;
  modality?: string;
  status?: string;
  eligible_for_promotion?: boolean;
  eligibility_notes?: string[];
  recurrence?: number;
  coherence?: number;
  stability_ari?: number;
  bio_share?: number;
  mean_quality?: number;
  artefact_flag?: boolean;
  nearest_known_species?: string | null;
  nearest_known_distance?: number | null;
  top_sites?: string[];
  habitats?: string[];
  representative_obs_ids?: string[];
  member_obs_ids?: string[];
  is_confirmed_species?: boolean;
  discovery_note?: string;
}

export interface RegistryResponse {
  updated_at?: string;
  promotion_thresholds?: JsonObject;
  total_entries?: number;
  promoted_count?: number;
  candidate_count?: number;
  entries?: RegistryEntry[];
}

export interface MediaStatus {
  obs_id?: string;
  media_included?: boolean;
  status?: string;
  files?: string[];
  kind?: string;
  requested?: string;
  detail?: string;
}

export interface AttributionResponse {
  count?: number;
  items?: JsonObject[];
}

export interface ReportJson {
  available?: boolean;
  html_url?: string;
  markdown?: string;
  html?: string;
  before_after?: JsonObject;
  registry?: JsonObject;
}

export interface SpectrogramJson {
  sample_rate_hz?: number;
  duration_s?: number;
  n_mels?: number;
  n_frames?: number;
  db_matrix?: number[][];
}

export const CONTRACT_GAPS = [
  "GET /api/events is an untyped object in OpenAPI.",
  "GET /api/registry is an untyped object in OpenAPI.",
  "GET /api/before-after is an untyped object in OpenAPI.",
  "GET /api/unknown-proof is an untyped object in OpenAPI.",
  "GET /api/xc-openset is an untyped object in OpenAPI.",
  "GET /api/twist-u1 is an untyped object in OpenAPI.",
  "GET /api/adaption is an untyped object in OpenAPI.",
  "GET /api/media/attribution is an untyped object in OpenAPI.",
  "GET /api/media/status/{obs_id} is an untyped object in OpenAPI.",
  "POST /api/analyze is an untyped object in OpenAPI.",
  "GET /api/ghost/summary, /audit, /cal-validation, /optimizer, and /detection-model are untyped objects in OpenAPI.",
  "GET /api/report and GET /api/reviews/export have empty OpenAPI response schemas.",
  "GET /api/metrics.accuracy_reconciliation and dataset are loosely typed objects.",
  "GET /api/ghost/trends does not list site_id in OpenAPI, and the live API did not filter by site_id.",
] as const;
