import { useState } from "react";
import { Beaker, Upload, Download, Play, CheckCircle2 } from "lucide-react";
import type { Options, Result } from "./types";
import { postImage, download } from "./api";

export function Experiments({ options }: { options: Options }) {
  const [file, setFile] = useState<File | null>(null),
    [busy, setBusy] = useState(false),
    [error, setError] = useState("");
  const [benchmark, setBenchmark] = useState<{
    results: {
      size: number;
      confidence: number;
      mean_ms: number;
      std_ms: number;
      count: number;
    }[];
    note: string;
  } | null>(null);
  const [comparison, setComparison] = useState<Result[]>([]);
  async function run(compare: boolean) {
    if (!file) return;
    setBusy(true);
    setError("");
    try {
      if (compare) {
        const rows = [];
        for (const model of ["yolo11n", "yolo11s"])
          rows.push(
            await postImage("detect", file, { ...options, model, prompts: [] }),
          );
        setComparison(rows);
      } else setBenchmark(await postImage("benchmark", file, options));
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }
  return (
    <section className="workspace-page">
      <div className="workspace-title">
        <Beaker />
        <div>
          <h2>Experiment workspace</h2>
          <p>Compare models and parameter choices on the same image.</p>
        </div>
      </div>
      <div className="notice">
        Results measure this machine and image. A faster configuration is not
        necessarily more accurate; accuracy requires a labeled test set.
      </div>
      <label className="drop-zone">
        <Upload />
        <strong>{file?.name ?? "Choose a test image"}</strong>
        <span>JPEG, PNG, WebP · maximum 10 MiB</span>
        <input
          aria-label="Experiment image"
          type="file"
          accept="image/jpeg,image/png,image/webp"
          disabled={busy}
          onChange={(e) => {
            setFile(e.target.files?.[0] ?? null);
            setBenchmark(null);
            setComparison([]);
          }}
        />
      </label>
      <div className="button-row">
        <button
          className="primary"
          disabled={!file || busy}
          onClick={() => run(false)}
        >
          <Play size={16} />
          {busy ? "Running experiment…" : "Benchmark 6 configurations"}
        </button>
        <button disabled={!file || busy} onClick={() => run(true)}>
          Compare YOLO11 nano + small
        </button>
      </div>
      {error && (
        <p role="alert" className="error">
          {error}
        </p>
      )}
      {benchmark && (
        <div className="panel">
          <div className="section-heading">
            <h3>Resolution × confidence</h3>
            <button
              onClick={() =>
                download(JSON.stringify(benchmark, null, 2), "benchmark.json")
              }
            >
              <Download size={14} />
              JSON
            </button>
          </div>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Resolution</th>
                  <th>Confidence</th>
                  <th>Mean latency</th>
                  <th>Std. deviation</th>
                  <th>Objects</th>
                </tr>
              </thead>
              <tbody>
                {benchmark.results.map((r) => (
                  <tr key={`${r.size}-${r.confidence}`}>
                    <td>{r.size}px</td>
                    <td>{r.confidence}</td>
                    <td>{r.mean_ms} ms</td>
                    <td>{r.std_ms} ms</td>
                    <td>{r.count}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="muted">{benchmark.note}</p>
        </div>
      )}
      {!!comparison.length && (
        <div className="comparison">
          {comparison.map((r) => (
            <article className="panel" key={r.model}>
              <h3>{r.model}</h3>
              <p>
                {r.inference_ms} ms · {r.detections.length} detections ·{" "}
                {r.device}
              </p>
              {r.detections.map((d, i) => (
                <div className="object-row" key={i}>
                  <span>{d.label}</span>
                  <span>{(d.confidence * 100).toFixed(1)}%</span>
                </div>
              ))}
            </article>
          ))}
        </div>
      )}
    </section>
  );
}

type Evaluation = {
  precision: number;
  recall: number;
  f1: number;
  mean_matched_iou: number | null;
  map50: number | null;
  map50_95: number | null;
  tp: number;
  fp: number;
  fn: number;
  method: string;
  confusion_matrix: { labels: string[]; values: number[][] };
  per_class: {
    label: string;
    ground_truth: number;
    precision: number;
    recall: number;
    f1: number;
    ap50: number | null;
  }[];
};
const example = {
  images: [
    {
      image_id: "replace-with-your-image-id",
      ground_truth: [{ label: "person", box: [10, 20, 100, 200] }],
      predictions: [
        { label: "person", box: [12, 21, 101, 199], confidence: 0.9 },
      ],
    },
  ],
  iou_threshold: 0.5,
  confidence_threshold: 0.25,
};
export function EvaluationWorkspace() {
  const [file, setFile] = useState<File | null>(null),
    [busy, setBusy] = useState(false),
    [result, setResult] = useState<Evaluation | null>(null),
    [error, setError] = useState("");
  async function run() {
    if (!file) return;
    setBusy(true);
    setError("");
    setResult(null);
    try {
      if (file.size > 10 * 1024 * 1024)
        throw new Error("Evaluation JSON must be 10 MiB or smaller");
      const data = JSON.parse(await file.text());
      const r = await fetch("/api/evaluate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(data),
      });
      const body = await r.json();
      if (!r.ok)
        throw new Error(
          typeof body.detail === "string"
            ? body.detail
            : JSON.stringify(body.detail),
        );
      setResult(body);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }
  const pct = (v: number | null) =>
    v === null ? "N/A" : `${(v * 100).toFixed(1)}%`;
  return (
    <section className="workspace-page">
      <div className="workspace-title">
        <CheckCircle2 />
        <div>
          <h2>Model evaluation</h2>
          <p>Measure predictions against independently labeled ground truth.</p>
        </div>
      </div>
      <div className="notice">
        Use matching pixel coordinates and class labels for predictions and
        ground truth. Include empty labeled images to count false positives.
        Missing ground-truth fields are rejected.
      </div>
      <div className="panel">
        <h3>Load labeled results</h3>
        <p className="muted">
          Upload JSON with an images array. Each item needs image_id,
          ground_truth, and predictions. Boxes use [x1, y1, x2, y2] in pixels.
          For mAP, supply predictions with a low inference threshold.
        </p>
        <div className="button-row">
          <label className="file-button">
            <Upload size={16} />
            {file?.name ?? "Choose evaluation JSON"}
            <input
              aria-label="Evaluation JSON"
              type="file"
              accept="application/json,.json"
              disabled={busy}
              onChange={(e) => {
                setFile(e.target.files?.[0] ?? null);
                setResult(null);
              }}
            />
          </label>
          <button
            onClick={() =>
              download(
                JSON.stringify(example, null, 2),
                "evaluation-format-example.json",
              )
            }
          >
            Download format example
          </button>
          <button className="primary" disabled={!file || busy} onClick={run}>
            {busy ? "Evaluating…" : "Evaluate labels"}
          </button>
        </div>
        <p className="small muted">
          The format example contains synthetic annotations only. Replace them
          with your labeled dataset before reporting performance.
        </p>
      </div>
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      {result && (
        <>
          <div className="metric-grid eval-metrics">
            {[
              ["Precision", result.precision],
              ["Recall", result.recall],
              ["F1 score", result.f1],
              ["Matched IoU", result.mean_matched_iou],
              ["mAP@50", result.map50],
              ["mAP@50:95", result.map50_95],
            ].map(([label, value]) => (
              <div className="metric" key={String(label)}>
                <span>{label}</span>
                <strong>{pct(value as number | null)}</strong>
              </div>
            ))}
          </div>
          <div className="panel">
            <div className="section-heading">
              <h3>Evaluation results</h3>
              <button
                onClick={() =>
                  download(
                    JSON.stringify(result, null, 2),
                    "evaluation-results.json",
                  )
                }
              >
                <Download size={14} />
                Export JSON
              </button>
            </div>
            <p>
              {result.tp} true positives · {result.fp} false positives ·{" "}
              {result.fn} false negatives
            </p>
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Class</th>
                    <th>Ground truth</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1</th>
                    <th>AP50</th>
                  </tr>
                </thead>
                <tbody>
                  {result.per_class.map((r) => (
                    <tr key={r.label}>
                      <td>{r.label}</td>
                      <td>{r.ground_truth}</td>
                      <td>{pct(r.precision)}</td>
                      <td>{pct(r.recall)}</td>
                      <td>{pct(r.f1)}</td>
                      <td>{pct(r.ap50)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="small muted">{result.method}</p>
          </div>
          <div className="panel">
            <h3>Confusion matrix</h3>
            <p className="muted">
              Rows: ground truth · columns: predictions · background represents
              missing or unmatched objects.
            </p>
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Actual / predicted</th>
                    {result.confusion_matrix.labels.map((l, i) => (
                      <th key={i}>{l}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {result.confusion_matrix.values.map((row, i) => (
                    <tr key={i}>
                      <th>{result.confusion_matrix.labels[i]}</th>
                      {row.map((v, j) => (
                        <td className={v ? "matrix-hit" : ""} key={j}>
                          {v}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </section>
  );
}
