// @vitest-environment jsdom
import { act, renderHook, cleanup } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useVision } from "./useVision";
import type { Options, Result } from "./types";
const options: Options = {
  model: "yolo11n",
  confidence: 0.25,
  size: 640,
  device: "auto",
  prompts: [],
  line: 0.5,
};
class Socket {
  static OPEN = 1;
  static instances: Socket[] = [];
  readyState = 1;
  onopen: (() => void) | null = null;
  onmessage: ((e: { data: string }) => void) | null = null;
  onerror: (() => void) | null = null;
  onclose: (() => void) | null = null;
  send = vi.fn();
  close = vi.fn();
  constructor() {
    Socket.instances.push(this);
  }
}
const prediction: Result = {
  detections: [],
  width: 640,
  height: 480,
  inference_ms: 20,
  load_ms: 0,
  model: "yolo11n",
  device: "cpu",
  crossings: { up: 0, down: 0 },
  timestamp: 1,
};
let track: { stop: ReturnType<typeof vi.fn> };
beforeEach(() => {
  vi.useFakeTimers();
  Socket.instances = [];
  vi.stubGlobal("WebSocket", Socket);
  track = { stop: vi.fn() };
  Object.defineProperty(navigator, "mediaDevices", {
    configurable: true,
    value: {
      getUserMedia: vi.fn().mockResolvedValue({ getTracks: () => [track] }),
    },
  });
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({
    drawImage: vi.fn(),
    setLineDash: vi.fn(),
    beginPath: vi.fn(),
    moveTo: vi.fn(),
    lineTo: vi.fn(),
    stroke: vi.fn(),
  } as never);
  vi.spyOn(HTMLCanvasElement.prototype, "toDataURL").mockReturnValue(
    "data:image/jpeg;base64,AA==",
  );
});
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  vi.useRealTimers();
});
function setup() {
  const hook = renderHook(() => useVision(options, 640, 10));
  const video = {
    play: vi.fn().mockResolvedValue(undefined),
    pause: vi.fn(),
    removeAttribute: vi.fn(),
    srcObject: null,
    readyState: 4,
    videoWidth: 640,
    videoHeight: 480,
    ended: false,
    currentTime: 1,
  };
  Object.assign(hook.result.current.video, { current: video });
  return { ...hook, video };
}
async function begin(hook: ReturnType<typeof setup>) {
  await act(() => hook.result.current.start());
  act(() => Socket.instances[0].onopen?.());
  return Socket.instances[0];
}
describe("stream lifecycle", () => {
  it("sends only one frame until a response arrives and honors pause", async () => {
    const hook = setup(),
      socket = await begin(hook);
    expect(socket.send).toHaveBeenCalledTimes(1);
    act(() => vi.advanceTimersByTime(1000));
    expect(socket.send).toHaveBeenCalledTimes(1);
    act(() => hook.result.current.pause());
    act(() => socket.onmessage?.({ data: JSON.stringify(prediction) }));
    act(() => vi.advanceTimersByTime(1000));
    expect(socket.send).toHaveBeenCalledTimes(1);
    act(() => hook.result.current.pause());
    expect(socket.send).toHaveBeenCalledTimes(2);
    expect(hook.result.current.samples).toHaveLength(1);
  });
  it("stops camera tracks and ignores late inference responses", async () => {
    const hook = setup(),
      socket = await begin(hook);
    act(() => hook.result.current.stop());
    act(() => socket.onmessage?.({ data: JSON.stringify(prediction) }));
    expect(track.stop).toHaveBeenCalled();
    expect(socket.close).toHaveBeenCalled();
    expect(hook.result.current.result).toBeNull();
    expect(hook.result.current.running).toBe(false);
  });
  it("shows inference errors and releases camera", async () => {
    const hook = setup(),
      socket = await begin(hook);
    act(() =>
      socket.onmessage?.({
        data: JSON.stringify({ error: "CUDA out of memory" }),
      }),
    );
    expect(hook.result.current.error).toContain("CUDA out of memory");
    expect(track.stop).toHaveBeenCalled();
  });
  it("reports permission denial without fabricating detections", async () => {
    vi.mocked(navigator.mediaDevices.getUserMedia).mockRejectedValue(
      new Error("Camera permission denied"),
    );
    const hook = setup();
    await act(() => hook.result.current.start());
    expect(hook.result.current.error).toBe("Camera permission denied");
    expect(hook.result.current.result).toBeNull();
    expect(hook.result.current.busy).toBe(false);
  });
  it("releases a camera that opens after the user stops", async () => {
    let resolve!: (value: MediaStream) => void;
    vi.mocked(navigator.mediaDevices.getUserMedia).mockReturnValue(
      new Promise((r) => {
        resolve = r;
      }) as Promise<MediaStream>,
    );
    const hook = setup();
    let pending!: Promise<void>;
    act(() => {
      pending = hook.result.current.start();
    });
    act(() => hook.result.current.stop());
    await act(async () => {
      resolve({ getTracks: () => [track] } as unknown as MediaStream);
      await pending;
    });
    expect(track.stop).toHaveBeenCalled();
    expect(Socket.instances).toHaveLength(0);
  });
  it("times out a stalled stream with a useful error", async () => {
    const hook = setup();
    await begin(hook);
    act(() => vi.advanceTimersByTime(180001));
    expect(hook.result.current.error).toContain("180 seconds");
    expect(track.stop).toHaveBeenCalled();
  });
});
