export type ConnectionStatus = "disconnected" | "connecting" | "connected" | "error";

export type ServerEventType =
  | "ready"
  | "partial"
  | "final"
  | "vad_status"
  | "chunk_ack"
  | "error"
  | "pong"
  | "info";

export interface ServerEvent {
  type: ServerEventType;
  session_id?: string;
  device?: string;
  compute_type?: string;
  denoising_enabled?: boolean;
  sample_rate?: number;
  text?: string;
  stable_prefix?: string;
  unstable_tail?: string;
  start_ms?: number;
  end_ms?: number;
  confidence?: number;
  segment_id?: string;
  speaking?: boolean;
  chunk_index?: number;
  processing_ms?: number;
  backlog?: number;
  message?: string;
}

export interface FinalSegment {
  id: string;
  text: string;
  startMs: number;
  endMs: number;
  confidence: number;
}

export interface MicDevice {
  deviceId: string;
  label: string;
}

export interface UploadResultSegment {
  text: string;
  start_ms: number;
  end_ms: number;
  confidence: number;
}

export interface UploadResult {
  text: string;
  language: string;
  duration_seconds: number;
  device_used: string;
  segments: UploadResultSegment[];
}

export interface ChunkStats {
  sent: number;
  processed: number;
  backlog: number;
  lastProcessingMs: number;
}

export interface AppError {
  id: string;
  message: string;
}

export interface ExtractResponse {
  success: boolean;
  data: Record<string, unknown> | null;
  error: string | null;
  raw_output: string | null;
}
