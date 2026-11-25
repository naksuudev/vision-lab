export type Detection = {
  label: string;
  class_id: number;
  confidence: number;
  box: number[];
  track_id: number | null;
  speed_px_s: number | null;
  path: number[][];
};
export type Result = {
  detections: Detection[];
  width: number;
  height: number;
  inference_ms: number;
  load_ms: number;
  model: string;
  device: string;
  crossings: { up: number; down: number };
  timestamp: number | null;
  processed_fps?: number | null;
};
export type Options = {
  model: string;
  confidence: number;
  size: number;
  device: string;
  prompts: string[];
  line: number;
};
export type Sample = {
  frame: number;
  fps: number | null;
  latency: number;
  count: number;
};
export type RecordRow = Detection & {
  frame: number;
  timestamp: string;
  model: string;
};
export type Hardware = {
  cuda_available: boolean;
  cpu_percent: number;
  ram_percent: number;
  gpu_name?: string;
  gpu_free_mb?: number;
  gpu_total_mb?: number;
};
