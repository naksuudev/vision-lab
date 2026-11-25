import { useEffect, useState } from "react";
import {
  Scan,
  Camera,
  Upload,
  Play,
  Pause,
  Square,
  Download,
  Activity,
  Cpu,
  Layers,
  SlidersHorizontal,
  Beaker,
  CheckCircle2,
  Image as ImageIcon,
  AlertCircle,
  Video,
  Info,
  RotateCcw,
} from "lucide-react";
import { useVision } from "./useVision";
import type { Options, Hardware } from "./types";
import Charts from "./Charts";
import { Experiments, EvaluationWorkspace } from "./Workspaces";
import { csv, download, postImage } from "./api";

export default function App() {
  const [tab, setTab] = useState("Detection"),
    [options, setOptions] = useState<Options>({
      model: "yolo11n",
      confidence: 0.25,
      size: 640,
      device: "auto",
      prompts: [],
      line: 0.5,
    });
  const [resolution, setResolution] = useState(1280),
    [targetFps, setTargetFps] = useState(10),
    [hardware, setHardware] = useState<Hardware | null>(null),
    [online, setOnline] = useState(false);
  const [prompts, setPrompts] = useState(""),
    [caption, setCaption] = useState(""),
    [captionBusy, setCaptionBusy] = useState(false);
  const vision = useVision(options, resolution, targetFps);
  const set = (key: keyof Options, value: Options[keyof Options]) =>
    setOptions((o) => ({ ...o, [key]: value }));
  useEffect(() => {
    let live = true;
    async function poll() {
      try {
        const h = await fetch("/api/health");
        if (live) setOnline(h.ok);
        const r = await fetch("/api/hardware");
        if (r.ok && live) setHardware(await r.json());
      } catch {
        if (live) setOnline(false);
      }
    }
    void poll();
    const t = setInterval(poll, 10000);
    return () => {
      live = false;
      clearInterval(t);
    };
  }, []);
  function changeTab(name: string) {
    if (name !== tab) {
      vision.clearSource();
      setCaption("");
      setTab(name);
    }
  }
  const latest = vision.samples.at(-1),
    count = vision.result?.detections.length;
  async function screenshot() {
    vision.canvas.current?.toBlob((blob) => {
      if (blob) download(blob, "vision-lab-capture.png");
    });
  }
  function exportResults(format: "json" | "csv") {
    const rows = vision.records.map(({ path, box, ...d }) => ({
      ...d,
      x1: box[0],
      y1: box[1],
      x2: box[2],
      y2: box[3],
    }));
    download(
      format === "json"
        ? JSON.stringify(
            {
              note: "Repeated per-frame observations, not unique objects. Confidence is not accuracy.",
              records: vision.records,
            },
            null,
            2,
          )
        : csv(rows),
      `vision-lab-detections.${format}`,
      format === "csv" ? "text/csv" : "application/json",
    );
  }
  async function describe() {
    if (!vision.imageBlob) return;
    setCaptionBusy(true);
    setCaption("");
    try {
      const r = await postImage("caption", vision.imageBlob);
      setCaption(`${r.caption} — Generated description; may be incorrect.`);
    } catch (e) {
      vision.setError(String(e));
    } finally {
      setCaptionBusy(false);
    }
  }
  const openVocab = options.model === "yolov8s-worldv2";
  return (
    <div className="app-shell">
      <header className="app-header">
        <a href="/" className="brand">
          <span className="brand-mark">
            <Scan size={22} />
          </span>
          <strong>Vision Lab</strong>
          <span className="tag">WORKSPACE</span>
        </a>
        <div className="header-status">
          <span className={`status-dot ${online ? "online" : ""}`} />
          {online ? "Inference service online" : "Backend offline"}
          <span className="divider" />
          <span className="local-label">Local processing</span>
        </div>
      </header>
      <main>
        <div className="page-heading">
          <div>
            <div className="eyebrow">COMPUTER VISION / ANALYSIS</div>
            <h1>See more. Measure precisely.</h1>
            <p>
              Detect objects, follow motion, and understand model performance.
            </p>
          </div>
          <div className="version">
            v0.1 <span>Research workspace</span>
          </div>
        </div>
        <nav className="tabs" aria-label="Workspace">
          {[
            ["Detection", Scan],
            ["Experiments", Beaker],
            ["Evaluation", CheckCircle2],
          ].map(([name, Icon]) => (
            <button
              key={String(name)}
              className={tab === name ? "active" : ""}
              onClick={() => changeTab(String(name))}
            >
              {typeof Icon !== "string" && <Icon size={17} />} {String(name)}
            </button>
          ))}
          <div className="tab-note">
            <Cpu size={14} />
            {hardware?.gpu_name ?? "CPU compatible"}
          </div>
        </nav>
        {tab === "Detection" ? (
          <>
            <div className="detection-layout">
              <aside className="controls panel">
                <h2>
                  <SlidersHorizontal size={17} />
                  Configuration
                </h2>
                <fieldset disabled={vision.busy || captionBusy}>
                  <div className="control-group">
                    <h3>INPUT SOURCE</h3>
                    <button
                      className="source-button"
                      onClick={() => {
                        setCaption("");
                        void vision.start("camera");
                      }}
                      disabled={vision.running}
                    >
                      <Camera size={17} />
                      <span>Browser camera</span>
                      <span className="key-hint">LIVE</span>
                    </button>
                    <label
                      className={`source-button ${vision.busy ? "disabled" : ""}`}
                    >
                      <Upload size={17} />
                      <span>Upload image / video</span>
                      <input
                        aria-label="Upload image or video"
                        type="file"
                        accept="image/jpeg,image/png,image/webp,video/*"
                        disabled={vision.busy || captionBusy}
                        onChange={(e) => {
                          const f = e.target.files?.[0];
                          if (f) {
                            setCaption("");
                            void vision.upload(f);
                          }
                          e.target.value = "";
                        }}
                      />
                    </label>
                    <p className="small muted">
                      Frames stay in memory. Images ≤10 MiB.
                    </p>
                  </div>
                  <div className="control-group">
                    <h3>INFERENCE</h3>
                    <label>
                      Model
                      <select
                        value={options.model}
                        onChange={(e) => {
                          setOptions((o) => ({
                            ...o,
                            model: e.target.value,
                            prompts: e.target.value.endsWith("worldv2")
                              ? prompts
                                  .split(",")
                                  .map((s) => s.trim())
                                  .filter(Boolean)
                              : [],
                          }));
                        }}
                      >
                        <option value="yolo11n">YOLO11 nano · fast</option>
                        <option value="yolo11s">YOLO11 small · balanced</option>
                        <option value="yolov8s-worldv2">
                          YOLO-World · optional
                        </option>
                      </select>
                    </label>
                    {openVocab && (
                      <label>
                        Object descriptions
                        <input
                          placeholder="mug, keyboard, backpack"
                          value={prompts}
                          onChange={(e) => {
                            setPrompts(e.target.value);
                            set(
                              "prompts",
                              e.target.value
                                .split(",")
                                .map((s) => s.trim())
                                .filter(Boolean),
                            );
                          }}
                        />
                        <span className="small muted">
                          Comma-separated. Descriptions may return no
                          detections.
                        </span>
                      </label>
                    )}
                    <label className="range-label">
                      Confidence threshold{" "}
                      <output>{Math.round(options.confidence * 100)}%</output>
                      <input
                        type="range"
                        min=".05"
                        max=".95"
                        step=".05"
                        value={options.confidence}
                        onChange={(e) =>
                          set("confidence", Number(e.target.value))
                        }
                      />
                    </label>
                    <div className="range-ends">
                      <span>More detections</span>
                      <span>Higher confidence</span>
                    </div>
                    <label>
                      Inference resolution
                      <select
                        value={options.size}
                        onChange={(e) => set("size", Number(e.target.value))}
                      >
                        <option value={320}>320 px · lighter</option>
                        <option value={640}>640 px · recommended</option>
                        <option value={960}>960 px · more detail</option>
                      </select>
                    </label>
                    <label>
                      Compute device
                      <select
                        value={options.device}
                        onChange={(e) => set("device", e.target.value)}
                      >
                        <option value="auto">Auto · GPU when available</option>
                        <option value="cpu">CPU</option>
                        <option value="cuda">NVIDIA CUDA</option>
                      </select>
                    </label>
                  </div>
                  <div className="control-group">
                    <h3>STREAM & TRACKING</h3>
                    <label>
                      Capture width
                      <select
                        value={resolution}
                        onChange={(e) => setResolution(Number(e.target.value))}
                      >
                        <option value={640}>640 px</option>
                        <option value={1280}>1280 px</option>
                        <option value={1920}>1920 px</option>
                      </select>
                    </label>
                    <label className="range-label">
                      Frame limit <output>{targetFps} FPS</output>
                      <input
                        type="range"
                        min="1"
                        max="30"
                        value={targetFps}
                        onChange={(e) => setTargetFps(Number(e.target.value))}
                      />
                    </label>
                    <label className="range-label">
                      Counting line{" "}
                      <output>{Math.round(options.line * 100)}% height</output>
                      <input
                        type="range"
                        min=".1"
                        max=".9"
                        step=".05"
                        value={options.line}
                        onChange={(e) => set("line", Number(e.target.value))}
                      />
                    </label>
                    <p className="small muted">
                      ByteTrack assigns temporary IDs. Changing source or line
                      resets crossing counts.
                    </p>
                  </div>
                </fieldset>
                <div className="control-footer">
                  <Info size={15} />
                  <span>Model weights download on first use.</span>
                </div>
              </aside>
              <section className="viewer-column">
                <div className="viewer panel">
                  <div className="viewer-heading">
                    <h2>
                      <Video size={17} />
                      Visual feed
                    </h2>
                    <span
                      className={`feed-status ${vision.running && !vision.paused ? "live" : ""}`}
                    >
                      {vision.busy
                        ? "PROCESSING"
                        : vision.paused
                          ? "PAUSED"
                          : vision.running
                            ? "LIVE"
                            : vision.source === "none"
                              ? "STANDBY"
                              : "CAPTURED"}
                    </span>
                  </div>
                  <div className="canvas-area">
                    <video
                      ref={vision.video}
                      muted
                      playsInline
                      className="capture-video"
                      aria-hidden="true"
                    />
                    <canvas
                      ref={vision.canvas}
                      className={vision.source === "none" ? "hidden" : ""}
                      aria-label="Visual feed with detection boxes and motion paths"
                    />
                    {vision.source === "none" && (
                      <div className="feed-empty">
                        <div className="viewfinder">
                          <Scan size={40} strokeWidth={1} />
                        </div>
                        <h2>Your scene, in focus.</h2>
                        <p>
                          Start your camera or upload an image
                          <br />
                          to begin visual analysis.
                        </p>
                        <button
                          className="primary"
                          disabled={vision.busy}
                          onClick={() => vision.start("camera")}
                        >
                          <Camera size={16} />
                          Start camera
                        </button>
                        <span>
                          80 standard object classes · optional custom
                          descriptions
                        </span>
                      </div>
                    )}
                    {vision.busy && (
                      <div className="busy-badge">
                        <span className="spinner" />
                        Processing · first use may download weights
                      </div>
                    )}
                  </div>
                  <div className="viewer-toolbar">
                    <div className="button-row">
                      {vision.running ? (
                        <>
                          <button onClick={vision.pause}>
                            {vision.paused ? (
                              <Play size={15} />
                            ) : (
                              <Pause size={15} />
                            )}{" "}
                            {vision.paused ? "Resume" : "Pause"}
                          </button>
                          <button onClick={vision.stop}>
                            <Square size={14} />
                            Stop
                          </button>
                        </>
                      ) : (
                        <button
                          disabled={vision.busy}
                          onClick={() =>
                            vision.source === "image" && vision.imageBlob
                              ? vision.analyze(vision.imageBlob)
                              : vision.start(
                                  vision.source === "video"
                                    ? "video"
                                    : "camera",
                                )
                          }
                        >
                          <Play size={15} />
                          {vision.source === "image"
                            ? "Analyze again"
                            : "Start"}
                        </button>
                      )}
                      <button
                        className="icon-button"
                        title="Save annotated screenshot"
                        aria-label="Save annotated screenshot"
                        disabled={!vision.result}
                        onClick={screenshot}
                      >
                        <ImageIcon size={17} />
                      </button>
                    </div>
                    <span className="small ellipsis">{vision.filename}</span>
                  </div>
                </div>
                {vision.error && (
                  <div className="error" role="alert">
                    <AlertCircle size={18} />
                    <span>{vision.error}</span>
                    <button
                      aria-label="Dismiss error"
                      onClick={() => vision.setError("")}
                    >
                      ×
                    </button>
                  </div>
                )}
                <div className="metric-grid">
                  <Metric
                    label="Objects detected"
                    value={count === undefined ? "—" : String(count)}
                    icon={<Layers size={15} />}
                  />
                  <Metric
                    label="Processing rate"
                    value={latest?.fps ? latest.fps.toFixed(1) : "—"}
                    unit="FPS"
                    icon={<Activity size={15} />}
                  />
                  <Metric
                    label="Inference latency"
                    value={
                      vision.result
                        ? vision.result.inference_ms.toFixed(0)
                        : "—"
                    }
                    unit="ms"
                    icon={<Cpu size={15} />}
                  />
                  <Metric
                    label="Line crossings"
                    value={
                      vision.result
                        ? String(
                            vision.result.crossings.up +
                              vision.result.crossings.down,
                          )
                        : "—"
                    }
                    unit="events"
                    icon={<Scan size={15} />}
                  />
                </div>
                <div className="confidence-note">
                  <Info size={16} />
                  <span>
                    Confidence reflects model certainty. Use labeled data in
                    Evaluation to measure accuracy.
                  </span>
                </div>
                {vision.source === "image" && (
                  <div className="caption-row">
                    <button
                      disabled={!vision.result || captionBusy || vision.busy}
                      onClick={describe}
                    >
                      {captionBusy
                        ? "Generating description…"
                        : "Describe scene (optional)"}
                    </button>
                    {caption && <p>{caption}</p>}
                  </div>
                )}
              </section>
              <aside className="results panel">
                <div className="section-heading">
                  <h2>Detected objects</h2>
                  <span className="count-badge">{count ?? 0}</span>
                </div>
                <div className="object-list">
                  {vision.result?.detections.length ? (
                    vision.result.detections.map((d, i) => (
                      <div
                        className="detection-item"
                        key={`${d.track_id}-${i}`}
                      >
                        <div>
                          <strong>{d.label}</strong>
                          <span>{(d.confidence * 100).toFixed(1)}%</span>
                        </div>
                        <div className="confidence-track">
                          <span style={{ width: `${d.confidence * 100}%` }} />
                        </div>
                        <small>
                          {d.track_id !== null
                            ? `Track #${d.track_id}`
                            : "Untracked"}
                          {d.speed_px_s !== null
                            ? ` · ${d.speed_px_s.toFixed(1)} px/s`
                            : ""}
                        </small>
                      </div>
                    ))
                  ) : (
                    <div className="results-empty">
                      <Layers size={26} strokeWidth={1} />
                      <p>
                        {vision.result
                          ? "No objects above threshold"
                          : "No detections yet"}
                      </p>
                      <span>
                        {vision.result
                          ? "Try a clearer image or lower confidence."
                          : "Recognized objects will appear here."}
                      </span>
                    </div>
                  )}
                </div>
                <div className="hardware">
                  <h3>HARDWARE STATUS</h3>
                  <div>
                    <span>Device</span>
                    <strong>{vision.result?.device ?? "Not selected"}</strong>
                  </div>
                  <div>
                    <span>CPU usage</span>
                    <strong>
                      {hardware ? `${hardware.cpu_percent}%` : "—"}
                    </strong>
                  </div>
                  <div>
                    <span>System memory</span>
                    <strong>
                      {hardware ? `${hardware.ram_percent}%` : "—"}
                    </strong>
                  </div>
                  {hardware?.gpu_total_mb && (
                    <div>
                      <span>GPU free</span>
                      <strong>
                        {hardware.gpu_free_mb} / {hardware.gpu_total_mb} MiB
                      </strong>
                    </div>
                  )}
                  <p className="small muted">
                    {hardware?.cuda_available
                      ? "CUDA available"
                      : "Automatic CPU fallback"}{" "}
                    · refreshed every 10s
                  </p>
                </div>
                <div className="export-controls">
                  <button
                    disabled={!vision.records.length}
                    onClick={() => exportResults("csv")}
                  >
                    <Download size={15} />
                    CSV
                  </button>
                  <button
                    disabled={!vision.records.length}
                    onClick={() => exportResults("json")}
                  >
                    <Download size={15} />
                    JSON
                  </button>
                </div>
              </aside>
            </div>
            <Charts
              samples={vision.samples}
              records={vision.records}
              onError={vision.setError}
            />
            <section className="panel history">
              <div className="section-heading">
                <div>
                  <h2>Detection history</h2>
                  <p>
                    Latest 20 observations ·{" "}
                    {vision.records.length.toLocaleString()} retained
                  </p>
                </div>
                <button
                  disabled={vision.running || vision.busy}
                  onClick={vision.reset}
                >
                  <RotateCcw size={14} />
                  Clear history
                </button>
              </div>
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Frame</th>
                      <th>Object</th>
                      <th>Confidence</th>
                      <th>Track ID</th>
                      <th>Speed</th>
                      <th>Model</th>
                    </tr>
                  </thead>
                  <tbody>
                    {vision.records
                      .slice(-20)
                      .reverse()
                      .map((r, i) => (
                        <tr key={i}>
                          <td>{r.frame}</td>
                          <td>{r.label}</td>
                          <td>{(r.confidence * 100).toFixed(1)}%</td>
                          <td>{r.track_id ?? "—"}</td>
                          <td>
                            {r.speed_px_s === null
                              ? "—"
                              : `${r.speed_px_s} px/s`}
                          </td>
                          <td>{r.model}</td>
                        </tr>
                      ))}
                  </tbody>
                </table>
                {!vision.records.length && (
                  <p className="history-empty">
                    Your session history will appear as frames are analyzed.
                  </p>
                )}
              </div>
            </section>
          </>
        ) : tab === "Experiments" ? (
          <Experiments options={options} />
        ) : (
          <EvaluationWorkspace />
        )}
        <footer>
          <span>
            Vision Lab <span className="footer-dot">·</span> Real observations.
            Measurable performance.
          </span>
          <span>YOLO / ByteTrack / PyTorch</span>
        </footer>
      </main>
    </div>
  );
}
function Metric({
  label,
  value,
  unit,
  icon,
}: {
  label: string;
  value: string;
  unit?: string;
  icon: React.ReactNode;
}) {
  return (
    <div className="metric">
      <span>
        {icon}
        {label}
      </span>
      <strong>
        {value}
        <small>{unit}</small>
      </strong>
    </div>
  );
}
