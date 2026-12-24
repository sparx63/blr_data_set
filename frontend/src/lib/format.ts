import type { ObservationState } from "../api/types";

export const STATE_LABEL: Record<ObservationState, string> = {
  known: "Known species",
  potential_unknown: "Needs a closer look",
  noise: "Not an animal",
  ambiguous: "Unclear",
};

export const STATE_HELP: Record<ObservationState, string> = {
  known: "The system is confident this matches a species it already knows.",
  potential_unknown: "This may be a potential discovery. It is an acoustic signature or visual pattern that still needs expert review.",
  noise: "Wind, machines, empty frames, or other sounds and pictures that are not animals.",
  ambiguous: "The evidence is mixed or weak, so the system will not make a firm call.",
};

export const STATE_COLOR: Record<ObservationState, string> = {
  known: "#16A34A",
  potential_unknown: "#D97706",
  noise: "#64748B",
  ambiguous: "#7C3AED",
};

export function prettyName(value: string | null | undefined): string {
  if (!value) return "Not named";
  return value
    .replaceAll("_", " ")
    .replaceAll("-", " ")
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

export function siteName(value: string): string {
  return value.replaceAll("_", " ");
}

export function habitatName(value: string): string {
  return prettyName(value);
}

export function pct(value: number | null | undefined, digits = 0): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "Unavailable";
  return `${(value * 100).toFixed(digits)}%`;
}

export function num(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "Unavailable";
  return value.toFixed(digits);
}

export function when(value: string | null | undefined): string {
  if (!value) return "Time unavailable";
  const d = new Date(value);
  if (Number.isNaN(d.getTime())) return value;
  return d.toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function isSimulatedId(obsId: string, pairNote?: string | null): boolean {
  if (obsId.startsWith("PAIR_") || obsId.startsWith("SIM_")) return true;
  const note = pairNote?.toLowerCase() ?? "";
  return note.includes("label join") || note.includes("conflict") || note.includes("synthetic");
}

export function associationLabel(type: string | undefined): string {
  switch (type) {
    case "independent_same_habitat":
      return "Sound and photo look like different animals in the same place. That is not treated as a conflict.";
    case "supporting_same_event":
      return "Sound and photo appear to support the same event.";
    case "contradictory_same_subject":
      return "Sound and photo disagree about the same animal.";
    case "single_modality":
      return "Only one kind of recording was available.";
    default:
      return "How the sound and photo were combined is unavailable.";
  }
}

export function trendLabel(value: string): string {
  switch (value) {
    case "GENUINE_LOSS":
      return "Likely real decline";
    case "GHOST_DECLINE":
      return "Looks like a decline, may be a survey change";
    case "FALSE_INCREASE":
      return "Looks like an increase, may be false detections";
    case "STABLE":
      return "Little change";
    case "GENUINE_GAIN":
      return "Likely real increase";
    case "insufficient_data":
      return "Not enough surveys";
    default:
      return prettyName(value);
  }
}

export function detectorLabel(value: string | undefined): string {
  switch (value) {
    case "animal":
      return "Animal";
    case "person":
      return "Person";
    case "vehicle":
      return "Vehicle";
    case "empty":
      return "Empty frame";
    default:
      return "Unavailable";
  }
}

export function reviewActionLabel(action: string): string {
  switch (action) {
    case "confirm":
      return "Confirm this reading";
    case "reject":
      return "Reject this reading";
    case "correct_species":
      return "Correct the species name";
    case "mark_uncertain":
      return "Mark as uncertain";
    case "annotate_event_interval":
      return "Mark a sound interval";
    case "review_cluster":
      return "Review the group";
    default:
      return prettyName(action);
  }
}
