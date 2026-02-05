"use client";

import { Line, LineChart, CartesianGrid, XAxis, YAxis, Legend } from "recharts";
import {
  ChartConfig,
  ChartContainer,
  ChartTooltip,
  ChartTooltipContent,
} from "@/components/ui/chart";

interface PredictionChartProps {
  data: { date: string; predicted: number; actual: number | null }[];
}

const chartConfig = {
  predicted: {
    label: "Predicted",
    color: "var(--chart-1)",
  },
  actual: {
    label: "Actual",
    color: "var(--chart-2)",
  },
} satisfies ChartConfig;

export function PredictionChart({ data }: PredictionChartProps) {
  const values = data
    .flatMap((d) => [d.predicted, d.actual])
    .filter((v): v is number => typeof v === "number" && Number.isFinite(v));

  const minValue = values.length ? Math.min(...values) : 0;
  const maxValue = values.length ? Math.max(...values) : 0;
  const range = maxValue - minValue;
  const padding = range > 0 ? range * 0.05 : Math.max(1, Math.abs(maxValue) * 0.05);

  const formatCurrencyTick = (value: number) => {
    const abs = Math.abs(value);
    if (abs >= 1_000_000) return `$${(value / 1_000_000).toFixed(2)}M`;
    if (abs >= 1_000) return `$${(value / 1_000).toFixed(1)}k`;
    return `$${value.toFixed(0)}`;
  };

  return (
    <ChartContainer config={chartConfig} className="h-72 w-full aspect-auto">
      <LineChart data={data} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" vertical={false} />
        <XAxis
          dataKey="date"
          tickLine={false}
          axisLine={false}
          tickMargin={8}
          fontSize={12}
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
        <Line
          type="monotone"
          dataKey="predicted"
          stroke="var(--color-predicted)"
          strokeWidth={2}
          dot={{ fill: "var(--color-predicted)" }}
          strokeDasharray="5 5"
        />
        <Line
          type="monotone"
          dataKey="actual"
          stroke="var(--color-actual)"
          strokeWidth={2}
          dot={{ fill: "var(--color-actual)" }}
          connectNulls={false}
        />
      </LineChart>
    </ChartContainer>
  );
}
