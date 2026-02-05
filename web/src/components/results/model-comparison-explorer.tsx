"use client";

import { useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, XAxis, YAxis, Cell } from "recharts";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Badge } from "@/components/ui/badge";
import { ChartContainer, ChartTooltip, ChartTooltipContent, ChartConfig } from "@/components/ui/chart";
import { ModelComparisonRow } from "@/lib/data/types";

interface ModelComparisonExplorerProps {
  rows: ModelComparisonRow[];
}

const COLORS = [
  "var(--chart-1)",
  "var(--chart-2)",
  "var(--chart-3)",
  "var(--chart-4)",
  "var(--chart-5)",
];

const metricOptions = [
  { key: "rmse", label: "RMSE (lower is better)", lowerIsBetter: true, format: (v: number) => v.toFixed(3) },
  { key: "nrmse", label: "NRMSE (lower is better)", lowerIsBetter: true, format: (v: number) => v.toFixed(3) },
  { key: "mae", label: "MAE (lower is better)", lowerIsBetter: true, format: (v: number) => v.toFixed(3) },
  { key: "mase", label: "MASE (lower is better)", lowerIsBetter: true, format: (v: number) => v.toFixed(3) },
  { key: "da", label: "Directional Accuracy", lowerIsBetter: false, format: (v: number) => `${v.toFixed(2)}%` },
  { key: "sharpeLong", label: "Sharpe (Long)", lowerIsBetter: false, format: (v: number) => v.toFixed(2) },
  { key: "sharpeLongShort", label: "Sharpe (Long/Short)", lowerIsBetter: false, format: (v: number) => v.toFixed(2) },
] as const;

type MetricKey = typeof metricOptions[number]["key"];

export function ModelComparisonExplorer({ rows }: ModelComparisonExplorerProps) {
  const symbols = useMemo(
    () => Array.from(new Set(rows.map((row) => row.symbol))).sort(),
    [rows]
  );
  const horizons = useMemo(
    () => Array.from(new Set(rows.map((row) => row.horizon))).sort((a, b) => a - b),
    [rows]
  );

  const [selectedSymbol, setSelectedSymbol] = useState<string>(symbols[0] ?? "");
  const [selectedHorizon, setSelectedHorizon] = useState<number>(horizons[0] ?? 1);
  const [selectedMetric, setSelectedMetric] = useState<MetricKey>("rmse");

  const filteredRows = useMemo(() => {
    return rows.filter(
      (row) => row.symbol === selectedSymbol && row.horizon === selectedHorizon
    );
  }, [rows, selectedHorizon, selectedSymbol]);

  const metricMeta = metricOptions.find((option) => option.key === selectedMetric) ?? metricOptions[0];
  const chartData = useMemo(() => {
    return [...filteredRows]
      .map((row, index) => ({
        name: row.model.toUpperCase(),
        value: row[selectedMetric] as number,
        fill: COLORS[index % COLORS.length],
      }))
      .sort((a, b) =>
        metricMeta.lowerIsBetter ? a.value - b.value : b.value - a.value
      );
  }, [filteredRows, metricMeta.lowerIsBetter, selectedMetric]);

  const bestRow = useMemo(() => {
    if (chartData.length === 0) return null;
    return chartData[0];
  }, [chartData]);

  const chartConfig = {
    value: { label: metricMeta.label, color: "var(--chart-1)" },
  } satisfies ChartConfig;

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader>
          <CardTitle>Forecasting Model Benchmarks</CardTitle>
          <CardDescription>
            Compare forecasting accuracy and trading Sharpe ratios across horizons.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="grid gap-3 md:grid-cols-3">
            <label className="space-y-2 text-sm">
              <span className="text-muted-foreground">Symbol</span>
              <select
                className="h-9 w-full rounded-md border border-input bg-background px-3 text-sm"
                value={selectedSymbol}
                onChange={(event) => setSelectedSymbol(event.target.value)}
              >
                {symbols.map((symbol) => (
                  <option key={symbol} value={symbol}>
                    {symbol}
                  </option>
                ))}
              </select>
            </label>
            <label className="space-y-2 text-sm">
              <span className="text-muted-foreground">Forecast Horizon (days)</span>
              <select
                className="h-9 w-full rounded-md border border-input bg-background px-3 text-sm"
                value={selectedHorizon}
                onChange={(event) => setSelectedHorizon(Number.parseInt(event.target.value, 10))}
              >
                {horizons.map((horizon) => (
                  <option key={horizon} value={horizon}>
                    {horizon}
                  </option>
                ))}
              </select>
            </label>
            <label className="space-y-2 text-sm">
              <span className="text-muted-foreground">Metric</span>
              <select
                className="h-9 w-full rounded-md border border-input bg-background px-3 text-sm"
                value={selectedMetric}
                onChange={(event) => setSelectedMetric(event.target.value as MetricKey)}
              >
                {metricOptions.map((option) => (
                  <option key={option.key} value={option.key}>
                    {option.label}
                  </option>
                ))}
              </select>
            </label>
          </div>
        </CardContent>
      </Card>

      <div className="grid gap-4 lg:grid-cols-[2fr_1fr] min-w-0">
        <Card className="min-w-0 overflow-hidden">
          <CardHeader>
            <CardTitle>{metricMeta.label}</CardTitle>
            <CardDescription>Model performance for the selected horizon.</CardDescription>
          </CardHeader>
          <CardContent className="max-h-[420px] overflow-auto">
            {chartData.length > 0 ? (
              <div className="min-w-[520px]">
                <ChartContainer config={chartConfig} className="h-80 w-full">
                  <BarChart data={chartData} layout="vertical" margin={{ left: 60, right: 24 }}>
                    <CartesianGrid strokeDasharray="3 3" horizontal={false} />
                    <XAxis type="number" tickLine={false} axisLine={false} fontSize={12} />
                    <YAxis type="category" dataKey="name" tickLine={false} axisLine={false} />
                    <ChartTooltip
                      content={<ChartTooltipContent />}
                      formatter={(value: number) => [metricMeta.format(value), metricMeta.label]}
                    />
                    <Bar dataKey="value" radius={[0, 4, 4, 0]}>
                      {chartData.map((entry, index) => (
                        <Cell key={`cell-${index}`} fill={entry.fill} />
                      ))}
                    </Bar>
                  </BarChart>
                </ChartContainer>
              </div>
            ) : (
              <p className="text-sm text-muted-foreground">No data available for this selection.</p>
            )}
          </CardContent>
        </Card>

        <Card className="min-w-0 overflow-hidden">
          <CardHeader>
            <CardTitle>Best Model</CardTitle>
            <CardDescription>Top performer for the selected metric.</CardDescription>
          </CardHeader>
          <CardContent className="max-h-[420px] space-y-3 overflow-auto">
            {bestRow ? (
              <>
                <div className="text-3xl font-semibold">{bestRow.name}</div>
                <div className="text-sm text-muted-foreground">{metricMeta.label}</div>
                <Badge variant="secondary">{metricMeta.format(bestRow.value)}</Badge>
                <p className="text-xs text-muted-foreground">
                  {metricMeta.lowerIsBetter ? "Lower is better." : "Higher is better."}
                </p>
              </>
            ) : (
              <p className="text-sm text-muted-foreground">No data available.</p>
            )}
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Metric Table</CardTitle>
          <CardDescription>Full accuracy and Sharpe statistics by model.</CardDescription>
        </CardHeader>
        <CardContent className="overflow-x-auto">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Model</TableHead>
                <TableHead className="text-right">MAE</TableHead>
                <TableHead className="text-right">RMSE</TableHead>
                <TableHead className="text-right">NRMSE</TableHead>
                <TableHead className="text-right">DA</TableHead>
                <TableHead className="text-right">Sharpe (L)</TableHead>
                <TableHead className="text-right">Sharpe (L/S)</TableHead>
                <TableHead className="text-right">MASE</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {filteredRows.map((row) => (
                <TableRow key={`${row.symbol}-${row.model}-${row.horizon}`}>
                  <TableCell className="font-medium uppercase">{row.model}</TableCell>
                  <TableCell className="text-right">{row.mae.toFixed(3)}</TableCell>
                  <TableCell className="text-right">{row.rmse.toFixed(3)}</TableCell>
                  <TableCell className="text-right">{row.nrmse.toFixed(3)}</TableCell>
                  <TableCell className="text-right">{row.da.toFixed(2)}%</TableCell>
                  <TableCell className="text-right">{row.sharpeLong.toFixed(2)}</TableCell>
                  <TableCell className="text-right">{row.sharpeLongShort.toFixed(2)}</TableCell>
                  <TableCell className="text-right">{row.mase.toFixed(2)}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </CardContent>
      </Card>
    </div>
  );
}