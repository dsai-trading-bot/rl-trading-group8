"use client";

import {
  Radar,
  RadarChart,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
  ResponsiveContainer,
  Legend,
} from "recharts";
import { ChartConfig, ChartContainer } from "@/components/ui/chart";
import { ModelComparison } from "@/lib/data/types";

interface MetricsRadarChartProps {
  data: ModelComparison[];
}

const COLORS = [
  "var(--chart-1)",
  "var(--chart-2)",
  "var(--chart-3)",
  "var(--chart-4)",
  "var(--chart-5)",
];

export function MetricsRadarChart({ data }: MetricsRadarChartProps) {
  // Normalize metrics to 0-100 scale for radar chart
  const metrics = ["totalReturn", "sharpeRatio", "winRate", "profitFactor"] as const;
  const metricLabels: Record<string, string> = {
    totalReturn: "Return",
    sharpeRatio: "Sharpe",
    winRate: "Win Rate",
    profitFactor: "Profit Factor",
  };

  // Find max values for normalization
  const maxValues: Record<string, number> = {};
  metrics.forEach((metric) => {
    maxValues[metric] = Math.max(...data.map((m) => Math.abs(m.metrics[metric])));
  });

  // Create radar chart data
  const chartData = metrics.map((metric) => {
    const point: Record<string, string | number> = {
      metric: metricLabels[metric],
    };
    data.forEach((model) => {
      const value = model.metrics[metric];
      const maxVal = maxValues[metric];
      // Normalize to 0-100
      point[model.modelName] = maxVal > 0 ? (value / maxVal) * 100 : 0;
    });
    return point;
  });

  const chartConfig: ChartConfig = {};
  data.forEach((model, index) => {
    chartConfig[model.modelName] = {
      label: model.modelName.charAt(0).toUpperCase() + model.modelName.slice(1),
      color: COLORS[index % COLORS.length],
    };
  });

  return (
    <ChartContainer config={chartConfig} className="h-[400px] w-full">
      <ResponsiveContainer width="100%" height="100%">
        <RadarChart data={chartData} cx="50%" cy="50%" outerRadius="80%">
          <PolarGrid />
          <PolarAngleAxis dataKey="metric" fontSize={12} />
          <PolarRadiusAxis angle={30} domain={[0, 100]} fontSize={10} />
          {data.map((model, index) => (
            <Radar
              key={model.modelName}
              name={model.modelName.charAt(0).toUpperCase() + model.modelName.slice(1)}
              dataKey={model.modelName}
              stroke={COLORS[index % COLORS.length]}
              fill={COLORS[index % COLORS.length]}
              fillOpacity={0.2}
              strokeWidth={2}
            />
          ))}
          <Legend />
        </RadarChart>
      </ResponsiveContainer>
    </ChartContainer>
  );
}
