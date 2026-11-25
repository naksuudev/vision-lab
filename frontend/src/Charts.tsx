import { useRef } from "react";
import { toPng } from "html-to-image";
import { Download } from "lucide-react";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  BarChart,
  Bar,
} from "recharts";
import type { Sample, RecordRow } from "./types";

export default function Charts({
  samples,
  records,
  onError,
}: {
  samples: Sample[];
  records: RecordRow[];
  onError: (s: string) => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const bins = Array.from({ length: 10 }, (_, i) => ({
    bin: `${i * 10}–${(i + 1) * 10}`,
    count: 0,
  }));
  const counts: Record<string, number> = {};
  for (const d of records) {
    bins[Math.min(9, Math.floor(d.confidence * 10))].count++;
    counts[d.label] = (counts[d.label] ?? 0) + 1;
  }
  const frequencies = Object.entries(counts)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 8)
    .map(([label, count]) => ({ label, count }));
  const axis = {
    stroke: "#89959d",
    fontSize: 11,
    tickLine: false,
    axisLine: false,
  };
  const tooltip = {
    contentStyle: {
      background: "#20272c",
      border: "1px solid #38434a",
      borderRadius: 8,
      color: "#eef2f4",
    },
    labelStyle: { color: "#aab5bd" },
  };
  async function png() {
    try {
      const url = await toPng(ref.current!, {
        backgroundColor: "#151a1e",
        pixelRatio: 2,
      });
      const a = document.createElement("a");
      a.href = url;
      a.download = "vision-lab-analytics.png";
      a.click();
    } catch (e) {
      onError(String(e));
    }
  }
  return (
    <section className="analytics" ref={ref}>
      <div className="section-heading">
        <div>
          <h2>Session analytics</h2>
          <p>Last 120 frames · up to 5,000 detection observations</p>
        </div>
        <button className="quiet" onClick={png}>
          <Download size={15} />
          Save graphs
        </button>
      </div>
      <div className="chart-grid">
        <div className="chart-card">
          <h3>
            Processing rate <span>frames / sec</span>
          </h3>
          {samples.length ? (
            <ResponsiveContainer width="100%" height={160}>
              <LineChart data={samples}>
                <CartesianGrid stroke="#293138" vertical={false} />
                <XAxis dataKey="frame" {...axis} />
                <YAxis {...axis} width={32} />
                <Tooltip {...tooltip} />
                <Line
                  name="FPS"
                  dataKey="fps"
                  stroke="#82c9b1"
                  strokeWidth={2}
                  dot={false}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <Empty />
          )}
        </div>
        <div className="chart-card">
          <h3>
            Inference latency <span>milliseconds</span>
          </h3>
          {samples.length ? (
            <ResponsiveContainer width="100%" height={160}>
              <LineChart data={samples}>
                <CartesianGrid stroke="#293138" vertical={false} />
                <XAxis dataKey="frame" {...axis} />
                <YAxis {...axis} width={38} />
                <Tooltip {...tooltip} />
                <Line
                  dataKey="latency"
                  stroke="#a2b9db"
                  strokeWidth={2}
                  dot={false}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <Empty />
          )}
        </div>
        <div className="chart-card">
          <h3>
            Confidence distribution <span>observations</span>
          </h3>
          {records.length ? (
            <ResponsiveContainer width="100%" height={160}>
              <BarChart data={bins}>
                <XAxis dataKey="bin" {...axis} interval={2} />
                <YAxis {...axis} width={30} />
                <Tooltip {...tooltip} />
                <Bar
                  dataKey="count"
                  fill="#82c9b1"
                  radius={[3, 3, 0, 0]}
                  isAnimationActive={false}
                />
              </BarChart>
            </ResponsiveContainer>
          ) : (
            <Empty />
          )}
        </div>
        <div className="chart-card">
          <h3>
            Objects per frame <span>detections</span>
          </h3>
          {samples.length ? (
            <ResponsiveContainer width="100%" height={160}>
              <LineChart data={samples}>
                <XAxis dataKey="frame" {...axis} />
                <YAxis {...axis} width={30} allowDecimals={false} />
                <Tooltip {...tooltip} />
                <Line
                  dataKey="count"
                  stroke="#d3bd82"
                  dot={false}
                  strokeWidth={2}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <Empty />
          )}
        </div>
        <div className="chart-card frequency">
          <h3>
            Object frequency{" "}
            <span>repeated observations, not unique objects</span>
          </h3>
          {records.length ? (
            <ResponsiveContainer width="100%" height={160}>
              <BarChart data={frequencies} layout="vertical">
                <XAxis type="number" {...axis} />
                <YAxis dataKey="label" type="category" {...axis} width={90} />
                <Tooltip {...tooltip} />
                <Bar
                  dataKey="count"
                  fill="#9bb3d5"
                  radius={[0, 3, 3, 0]}
                  isAnimationActive={false}
                />
              </BarChart>
            </ResponsiveContainer>
          ) : (
            <Empty />
          )}
        </div>
      </div>
    </section>
  );
}
function Empty() {
  return (
    <div className="chart-empty">
      <div className="empty-grid" />
      <span>Waiting for detection data</span>
    </div>
  );
}
