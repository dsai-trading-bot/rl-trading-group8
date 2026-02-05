"use client";

import { Line, LineChart, CartesianGrid, XAxis, YAxis, Legend } from "recharts";
import {
  ChartConfig,
  ChartContainer,
  ChartTooltip,
  ChartTooltipContent,
} from "@/components/ui/chart";
import { ModelComparison } from "@/lib/data/types";

interface EquityCurveComparisonProps {
  data: ModelComparison[];
}

const COLORS = [
  "var(--chart-1)",
  "var(--chart-2)",
  "var(--chart-3)",
  "var(--chart-4)",
  "var(--chart-5)",
];

export function EquityCurveComparison({ data }: EquityCurveComparisonProps) {
  // Merge all equity curves into a single dataset
  const allDates = new Set<string>();
  data.forEach((model) => {
    model.equityCurve.forEach((point) => allDates.add(point.date));
  });

  const sortedDates = Array.from(allDates).sort();
  
  const chartData = sortedDates.map((date) => {
    const point: Record<string, string | number> = { date };
    data.forEach((model) => {
      const equityPoint = model.equityCurve.find((p) => p.date === date);
      point[model.modelName] = equityPoint?.equity || 0;
    });
    return point;
  });

  // Sample every nth point if too many data points
  const maxPoints = 50;
  const sampledData = chartData.length > maxPoints
    ? chartData.filter((_, i) => i % Math.ceil(chartData.length / maxPoints) === 0 || i === chartData.length - 1)
    : chartData;

  const chartConfig: ChartConfig = {};
  data.forEach((model, index) => {
    chartConfig[model.modelName] = {
      label: model.modelName.charAt(0).toUpperCase() + model.modelName.slice(1),
      color: COLORS[index % COLORS.length],
    };
  });

  const seriesKeys = data.map((m) => m.modelName);
  const allValues = sampledData.flatMap((row) =>
    seriesKeys
      .map((key) => row[key])
      .filter((v): v is number => typeof v === "number" && Number.isFinite(v))
  );

  const minValue = allValues.length ? Math.min(...allValues) : 0;
  const maxValue = allValues.length ? Math.max(...allValues) : 0;
  const range = maxValue - minValue;
  const padding = range > 0 ? range * 0.05 : Math.max(1, Math.abs(maxValue) * 0.05);

  const formatCurrencyTick = (value: number) => {
    const abs = Math.abs(value);
    if (abs >= 1_000_000) return `$${(value / 1_000_000).toFixed(2)}M`;
    if (abs >= 1_000) return `$${(value / 1_000).toFixed(1)}k`;
    return `$${value.toFixed(0)}`;
  };

  return (
    <ChartContainer config={chartConfig} className="h-96 w-full aspect-auto">
      <LineChart
        data={sampledData}
        margin={{ top: 10, right: 30, left: 0, bottom: 0 }}
      >
        <CartesianGrid strokeDasharray="3 3" vertical={false} />
        <XAxis
          dataKey="date"
          tickLine={false}
          axisLine={false}
          tickMargin={8}
          fontSize={12}
          interval="preserveStartEnd"
        />
        <YAxis
          tickLine={false}
          axisLine={false}
          tickMargin={8}
          fontSize={12}
          domain={[minValue - padding, maxValue + padding]}
          tickCount={6}
          tickFormatter={formatCurrencyTick}
        />
        <ChartTooltip content={<ChartTooltipContent />} />
        <Legend />
        {data.map((model, index) => (
          <Line
            key={model.modelName}
            type="monotone"
            dataKey={model.modelName}
            stroke={COLORS[index % COLORS.length]}
            strokeWidth={2}
            dot={false}
          />
        ))}
      </LineChart>
    </ChartContainer>
  );
}
