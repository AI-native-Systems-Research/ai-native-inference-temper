/** Persisted records exposed by the research and deployment-control API. */
export type SendResearchAction = (
  action: "review" | "chat",
  body: Record<string, unknown>,
) => Promise<void>;

export interface CandidateReviewData {
  id: string;
  status: "pending" | "approved" | "rejected";
  round: number;
  baseline: string;
  release: string;
  direction?: string;
  limitations?: string;
  writeup?: {
    title?: string;
    what_changed?: unknown;
    why_it_worked?: unknown;
    how_it_works?: unknown;
    limitations?: string;
  };
  evidence?: {
    e2e_tps_gain?: number;
    repeat_e2e_tps_gain?: number;
    [key: string]: unknown;
  };
  changes?: { path: string; diff: string; truncated?: boolean }[];
}

export interface GuidanceMessage {
  id: string;
  role: string;
  text: string;
  status?: string;
  error?: string;
}

export interface CodingBenchmark {
  dataset?: string;
  status?: string;
  solved?: number;
  evaluated?: number;
  failures?: number;
  tasks?: {
    attempt: string;
    instance_id: string;
    status: string;
    error?: string;
  }[];
}

export interface SealedTrace {
  id: string;
  requests: number;
  duration_seconds: number;
}
