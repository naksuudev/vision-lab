import { useEffect, useRef, useState } from "react";
import type { Options, Result, Sample, RecordRow } from "./types";
import { postImage } from "./api";

export function drawResult(
  canvas: HTMLCanvasElement,
  source: CanvasImageSource,
  width: number,
  height: number,
  result: Result | null,
  line: number,
  tracking: boolean,
) {
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d")!;
  ctx.drawImage(source, 0, 0, width, height);
  ctx.lineWidth = Math.max(2, width / 500);
  ctx.font = `${Math.max(14, width / 70)}px monospace`;
  if (tracking) {
    ctx.strokeStyle = "#d8c98b";
    ctx.setLineDash([8, 8]);
    ctx.beginPath();
    ctx.moveTo(0, height * line);
    ctx.lineTo(width, height * line);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  for (const d of result?.detections ?? []) {
    ctx.strokeStyle = "#77d6b4";
    ctx.fillStyle = "#77d6b4";
    const [x1, y1, x2, y2] = d.box;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const label = `${d.label} ${Math.round(d.confidence * 100)}%${d.track_id !== null ? ` · #${d.track_id}` : ""}`;
    const textHeight = Math.max(20, width / 50),
      labelWidth = ctx.measureText(label).width + 12;
    const labelY = Math.max(0, y1 - textHeight);
    ctx.fillRect(
      Math.min(x1, width - labelWidth),
      labelY,
      labelWidth,
      textHeight,
    );
    ctx.fillStyle = "#10251f";
    ctx.fillText(
      label,
      Math.max(0, Math.min(x1, width - labelWidth)) + 6,
      labelY + textHeight * 0.75,
    );
    if (d.path.length > 1) {
      ctx.beginPath();
      ctx.moveTo(...(d.path[0] as [number, number]));
      for (const p of d.path.slice(1)) ctx.lineTo(...(p as [number, number]));
      ctx.stroke();
    }
  }
}

export function useVision(
  options: Options,
  resolution: number,
  targetFps: number,
) {
  const video = useRef<HTMLVideoElement>(null),
    canvas = useRef<HTMLCanvasElement>(null);
  const socket = useRef<WebSocket | null>(null),
    media = useRef<MediaStream | null>(null),
    timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const active = useRef(false),
    generation = useRef(0),
    inFlight = useRef(false),
    capture = useRef<HTMLCanvasElement | null>(null);
  const config = useRef({ options, resolution, targetFps });
  config.current = { options, resolution, targetFps };
  const [source, setSource] = useState<"none" | "image" | "camera" | "video">(
    "none",
  );
  const sourceRef = useRef(source);
  sourceRef.current = source;
  const [running, setRunning] = useState(false),
    [paused, setPaused] = useState(false),
    [busy, setBusy] = useState(false),
    [error, setError] = useState("");
  const [result, setResult] = useState<Result | null>(null),
    [samples, setSamples] = useState<Sample[]>([]),
    [records, setRecords] = useState<RecordRow[]>([]);
  const [imageBlob, setImageBlob] = useState<Blob | null>(null),
    [filename, setFilename] = useState("No source selected");
  const frame = useRef(0),
    objectUrl = useRef(""),
    watchdog = useRef<ReturnType<typeof setTimeout> | null>(null);
  const lastResponse = useRef<number | null>(null);
  function accept(value: Result) {
    frame.current += 1;
    setResult(value);
    setSamples((prev) =>
      [
        ...prev,
        {
          frame: frame.current,
          fps: value.processed_fps ?? null,
          latency: value.inference_ms,
          count: value.detections.length,
        },
      ].slice(-120),
    );
    setRecords((prev) =>
      [
        ...prev,
        ...value.detections.map((d) => ({
          ...d,
          frame: frame.current,
          timestamp: new Date().toISOString(),
          model: value.model,
        })),
      ].slice(-5000),
    );
  }
  function stop() {
    generation.current++;
    active.current = false;
    inFlight.current = false;
    if (timer.current) clearTimeout(timer.current);
    if (watchdog.current) clearTimeout(watchdog.current);
    socket.current?.close();
    socket.current = null;
    media.current?.getTracks().forEach((t) => t.stop());
    media.current = null;
    video.current?.pause();
    if (video.current) video.current.srcObject = null;
    setRunning(false);
    setPaused(false);
    setBusy(false);
  }
  useEffect(
    () => () => {
      active.current = false;
      generation.current++;
      socket.current?.close();
      media.current?.getTracks().forEach((t) => t.stop());
      if (timer.current) clearTimeout(timer.current);
      if (watchdog.current) clearTimeout(watchdog.current);
      if (objectUrl.current) URL.revokeObjectURL(objectUrl.current);
    },
    [],
  );
  function clearSource() {
    stop();
    reset();
    setSource("none");
    sourceRef.current = "none";
    setImageBlob(null);
    setFilename("No source selected");
  }
  function reset() {
    setSamples([]);
    setRecords([]);
    frame.current = 0;
    setResult(null);
  }
  function sendFrame() {
    if (
      !active.current ||
      inFlight.current ||
      socket.current?.readyState !== WebSocket.OPEN
    )
      return;
    const v = video.current!;
    if (v.ended) {
      stop();
      return;
    }
    if (v.readyState < 2) {
      timer.current = setTimeout(sendFrame, 100);
      return;
    }
    const snapshot = document.createElement("canvas");
    const scale = Math.min(1, config.current.resolution / v.videoWidth);
    snapshot.width = Math.round(v.videoWidth * scale);
    snapshot.height = Math.round(v.videoHeight * scale);
    snapshot
      .getContext("2d")!
      .drawImage(v, 0, 0, snapshot.width, snapshot.height);
    capture.current = snapshot;
    if (canvas.current)
      drawResult(
        canvas.current,
        snapshot,
        snapshot.width,
        snapshot.height,
        null,
        config.current.options.line,
        true,
      );
    inFlight.current = true;
    socket.current.send(
      JSON.stringify({
        image: snapshot.toDataURL("image/jpeg", 0.82),
        timestamp:
          sourceRef.current === "video"
            ? v.currentTime
            : performance.now() / 1000,
        options: config.current.options,
      }),
    );
    watchdog.current = setTimeout(() => {
      setError(
        "No inference response after 180 seconds. Check the backend terminal and model download connection.",
      );
      stop();
    }, 180000);
  }
  function connect() {
    const epoch = generation.current;
    const ws = new WebSocket(
      `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/api/stream`,
    );
    socket.current = ws;
    lastResponse.current = null;
    ws.onopen = () => {
      if (epoch !== generation.current) return;
      setBusy(false);
      setRunning(true);
      active.current = true;
      sendFrame();
    };
    ws.onmessage = (event) => {
      if (epoch !== generation.current) return;
      if (watchdog.current) clearTimeout(watchdog.current);
      inFlight.current = false;
      try {
        const value = JSON.parse(event.data);
        if (value.error) throw new Error(value.error);
        const now = performance.now();
        value.processed_fps = lastResponse.current
          ? 1000 / (now - lastResponse.current)
          : null;
        lastResponse.current = now;
        accept(value);
        const snap = capture.current!;
        if (canvas.current)
          drawResult(
            canvas.current,
            snap,
            value.width,
            value.height,
            value,
            config.current.options.line,
            true,
          );
        if (active.current)
          timer.current = setTimeout(
            sendFrame,
            1000 / config.current.targetFps,
          );
      } catch (e) {
        setError(String(e));
        stop();
      }
    };
    ws.onerror = () => {
      if (epoch === generation.current) {
        setError(
          "Cannot connect to the inference stream. Check that the backend is running.",
        );
        stop();
      }
    };
    ws.onclose = () => {
      if (epoch === generation.current) {
        setError("The inference connection closed. Start again to reconnect.");
        stop();
      }
    };
  }
  async function start(kind: "camera" | "video" = "camera") {
    stop();
    reset();
    setError("");
    setBusy(true);
    const epoch = generation.current;
    try {
      const v = video.current!;
      if (kind === "camera") {
        if (!navigator.mediaDevices?.getUserMedia)
          throw new Error(
            "Camera access requires localhost or HTTPS and browser permission. Image upload works without a camera.",
          );
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            width: { ideal: resolution },
            height: { ideal: Math.round((resolution * 9) / 16) },
          },
          audio: false,
        });
        if (epoch !== generation.current) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        media.current = stream;
        v.removeAttribute("src");
        v.srcObject = stream;
        setFilename("Browser camera");
      } else {
        if (!objectUrl.current) throw new Error("Upload a video first.");
        v.src = objectUrl.current;
        if (v.ended) v.currentTime = 0;
      }
      setSource(kind);
      sourceRef.current = kind;
      await v.play();
      if (epoch === generation.current) connect();
    } catch (e) {
      if (epoch === generation.current) {
        setError(e instanceof Error ? e.message : String(e));
        stop();
      }
    }
  }
  function pause() {
    if (!running) return;
    if (paused) {
      active.current = true;
      setPaused(false);
      if (sourceRef.current === "video")
        void video.current?.play().catch((e) => {
          setError(String(e));
          stop();
        });
      sendFrame();
    } else {
      active.current = false;
      setPaused(true);
      if (timer.current) clearTimeout(timer.current);
      if (sourceRef.current === "video") video.current?.pause();
    }
  }
  async function analyze(blob: Blob) {
    setBusy(true);
    setError("");
    const epoch = generation.current;
    try {
      const value = await postImage("detect", blob, config.current.options);
      if (epoch !== generation.current) return;
      const bitmap = await createImageBitmap(blob);
      if (epoch !== generation.current) {
        bitmap.close();
        return;
      }
      if (canvas.current)
        drawResult(
          canvas.current,
          bitmap,
          value.width,
          value.height,
          value,
          config.current.options.line,
          false,
        );
      bitmap.close();
      accept(value);
    } catch (e) {
      if (epoch === generation.current)
        setError(e instanceof Error ? e.message : String(e));
    } finally {
      if (epoch === generation.current) setBusy(false);
    }
  }
  async function upload(file: File) {
    stop();
    reset();
    setError("");
    setFilename(file.name);
    setImageBlob(null);
    setSource("none");
    sourceRef.current = "none";
    if (objectUrl.current) URL.revokeObjectURL(objectUrl.current);
    objectUrl.current = "";
    if (file.type.startsWith("video/")) {
      objectUrl.current = URL.createObjectURL(file);
      setSource("video");
      sourceRef.current = "video";
      setResult(null);
      await start("video");
      return;
    }
    if (!file.type.startsWith("image/")) {
      setError("Select a JPEG, PNG, WebP image or a browser-supported video.");
      return;
    }
    if (file.size > 10 * 1024 * 1024) {
      setError("Images must be 10 MiB or smaller.");
      return;
    }
    setSource("image");
    sourceRef.current = "image";
    setImageBlob(file);
    setBusy(true);
    const epoch = generation.current;
    try {
      const bitmap = await createImageBitmap(file);
      if (epoch !== generation.current) {
        bitmap.close();
        return;
      }
      if (canvas.current)
        drawResult(
          canvas.current,
          bitmap,
          bitmap.width,
          bitmap.height,
          null,
          options.line,
          false,
        );
      bitmap.close();
      await analyze(file);
    } catch (e) {
      if (epoch === generation.current) {
        setError(String(e));
        setBusy(false);
      }
    }
  }
  return {
    video,
    canvas,
    source,
    running,
    paused,
    busy,
    error,
    setError,
    result,
    samples,
    records,
    imageBlob,
    filename,
    start,
    stop,
    pause,
    upload,
    analyze,
    reset,
    clearSource,
  };
}
