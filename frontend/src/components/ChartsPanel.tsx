import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { FlowRegionPayload, ReynoldsDistributionPayload } from "../types/contracts";

interface ChartsPanelProps {
  distribution: ReynoldsDistributionPayload | null;
  regions: FlowRegionPayload | null;
}

const FLOW_COLORS: Record<string, string> = {
  Laminar: "#0c7bdc",
  Transitional: "#f59e0b",
  Turbulent: "#d62839",
};

export function ChartsPanel({ distribution, regions }: ChartsPanelProps) {
  const distributionData = distribution
    ? distribution.bins.map((bin, index) => ({
        index: index + 1,
        mid: (bin.bin_start + bin.bin_end) / 2,
        count: bin.count,
      }))
    : [];

  const regionPoints = regions?.points ?? [];
  const laminar = regionPoints.filter((point) => point.flow_type === "Laminar");
  const transitional = regionPoints.filter((point) => point.flow_type === "Transitional");
  const turbulent = regionPoints.filter((point) => point.flow_type === "Turbulent");

  return (
    <section className="charts-grid">
      <article className="card chart-card">
        <h2>Reynolds Distribution</h2>
        <p className="card-subtitle">Histogram bins from backend-generated physics/ML dataset.</p>

        <div className="chart-wrap">
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={distributionData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#9fbec8" />
              <XAxis dataKey="index" />
              <YAxis />
              <Tooltip />
              <Legend />
              <Bar dataKey="count" fill="#0c7bdc" name="Samples" radius={[6, 6, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>

        {distribution && (
          <p className="threshold-note">
            Laminar limit: Re &lt;= {distribution.thresholds.laminar_max} | Turbulent start: Re &gt;=
            {" "}
            {distribution.thresholds.turbulent_min}
          </p>
        )}
      </article>

      <article className="card chart-card">
        <h2>Flow Classification Regions</h2>
        <p className="card-subtitle">Scatter of diameter vs velocity colored by predicted class.</p>

        <div className="chart-wrap">
          <ResponsiveContainer width="100%" height={280}>
            <ScatterChart margin={{ top: 20, right: 20, bottom: 8, left: 8 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#9fbec8" />
              <XAxis
                type="number"
                dataKey="diameter"
                name="Diameter"
                unit=" m"
                domain={["dataMin", "dataMax"]}
              />
              <YAxis
                type="number"
                dataKey="velocity"
                name="Velocity"
                unit=" m/s"
                domain={["dataMin", "dataMax"]}
              />
              <Tooltip cursor={{ strokeDasharray: "3 3" }} />
              <Legend />
              <Scatter data={laminar} name="Laminar" fill={FLOW_COLORS.Laminar} />
              <Scatter data={transitional} name="Transitional" fill={FLOW_COLORS.Transitional} />
              <Scatter data={turbulent} name="Turbulent" fill={FLOW_COLORS.Turbulent} />
            </ScatterChart>
          </ResponsiveContainer>
        </div>
      </article>
    </section>
  );
}
