"use client";

import { useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, XAxis, YAxis, Cell } from "recharts";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Badge } from "@/components/ui/badge";
import { ChartContainer, ChartTooltip, ChartTooltipContent, ChartConfig } from "@/components/ui/chart";
import { FinalComparisonRow } from "@/lib/data/types";

interface FinalComparisonExplorerProps {
  rows: FinalComparisonRow[];
}

const COLORS = [
  "var(--chart-1)",
  "var(--chart-2)",
  "var(--chart-3)",
  "var(--chart-4)",
  "var(--chart-5)",
];

export function FinalComparisonExplorer({ rows }: FinalComparisonExplorerProps) {
  const symbols = useMemo(
    () => Array.from(new Set(rows.map((row) => row.symbol))).sort(),
    [rows]
  );
  const metrics = useMemo(
    () => Array.from(new Set(rows.map((row) => row.metric))).sort(),
    [rows]
  );

  const [selectedSymbol, setSelectedSymbol] = useState<string>("All");
  const [selectedMetric, setSelectedMetric] = useState<string>("All");
  const [selectedSentiment, setSelectedSentiment] = useState<string>("All");

  const filteredRows = useMemo(() => {
    return rows.filter((row) => {
      const matchSymbol = selectedSymbol === "All" || row.symbol === selectedSymbol;
      const matchMetric = selectedMetric === "All" || row.metric === selectedMetric;
      const matchSentiment =
        selectedSentiment === "All" ||
        (selectedSentiment === "With" && row.sentiment) ||
        (selectedSentiment === "Without" && !row.sentiment);
      return matchSymbol && matchMetric && matchSentiment;
    });
  }, [rows, selectedMetric, selectedSentiment, selectedSymbol]);

  const topRows = useMemo(() => {
    return [...filteredRows]
      .sort((a, b) => b.returnPercent - a.returnPercent)
      .slice(0, 10);
  }, [filteredRows]);

  const chartData = topRows.map((row, index) => ({
    name: `${row.symbol} • ${row.metric.toUpperCase()} • ${row.sentiment ? "S" : "NS"}`,
    value: row.returnPercent,
    fill: COLORS[index % COLORS.length],
  }));

  const chartConfig = {
    value: { label: "Return %", color: "var(--chart-1)" },
  } satisfies ChartConfig;

  const bestRow = topRows[0];

  const renderYAxisTick = ({ x, y, payload }: { x: number; y: number; payload: { value: string } }) => (
    <text
      x={x}
      y={y}
      dy={4}
      textAnchor="end"
      className="fill-muted-foreground text-xs whitespace-nowrap"
    >
      {payload.value}
    </text>
  );

  return (
    <div className="space-y-6 max-w-full overflow-x-auto">
      <Card>
        <CardHeader>
          <CardTitle>RL Strategy Summary</CardTitle>
          <CardDescription>
            Filter by symbol, reward metric, and sentiment to compare aggregated returns.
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
                <option value="All">All symbols</option>
                {symbols.map((symbol) => (
                  <option key={symbol} value={symbol}>
                    {symbol}
                  </option>
                ))}
              </select>
            </label>
            <label className="space-y-2 text-sm">
              <span className="text-muted-foreground">Reward Metric</span>
              <select
                className="h-9 w-full rounded-md border border-input bg-background px-3 text-sm"
                value={selectedMetric}
                onChange={(event) => setSelectedMetric(event.target.value)}
              >
                <option value="All">All metrics</option>
                {metrics.map((metric) => (
                  <option key={metric} value={metric}>
                    {metric.toUpperCase()}
                  </option>
                ))}
              </select>
            </label>
            <label className="space-y-2 text-sm">
              <span className="text-muted-foreground">Sentiment Features</span>
              <select
                className="h-9 w-full rounded-md border border-input bg-background px-3 text-sm"
                value={selectedSentiment}
                onChange={(event) => setSelectedSentiment(event.target.value)}
              >
                <option value="All">All runs</option>
                <option value="With">With sentiment</option>
                <option value="Without">Without sentiment</option>
              </select>
            </label>
          </div>
        </CardContent>
      </Card>

      <div className="grid gap-4 lg:grid-cols-[2fr_1fr] min-w-0">
        <Card className="min-w-0 overflow-hidden">
          <CardHeader>
            <CardTitle>Top Return Scenarios</CardTitle>
            <CardDescription>Top 10 combinations by total return.</CardDescription>
          </CardHeader>
          <CardContent className="max-h-[420px] overflow-auto">
            {chartData.length > 0 ? (
              <div className="min-w-[520px]">
                <ChartContainer config={chartConfig} className="h-80 w-full">
                  <BarChart data={chartData} layout="vertical" margin={{ left: 160, right: 24 }}>
                    <CartesianGrid strokeDasharray="3 3" horizontal={false} />
                    <XAxis type="number" tickLine={false} axisLine={false} fontSize={12} />
                    <YAxis
                      type="category"
                      dataKey="name"
                      tickLine={false}
                      axisLine={false}
                      tickMargin={8}
                      width={10}
                      tick={renderYAxisTick}
                    />
                    <ChartTooltip
                      content={<ChartTooltipContent />}
                      formatter={(value: number) => [`${value.toFixed(2)}%`, "Return"]}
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
              <p className="text-sm text-muted-foreground">No data available for this filter.</p>
            )}
          </CardContent>
        </Card>

        <Card className="min-w-0 overflow-hidden">
          <CardHeader>
            <CardTitle>Best Scenario</CardTitle>
            <CardDescription>Highest return in the filtered view.</CardDescription>
          </CardHeader>
          <CardContent className="max-h-[420px] space-y-3 overflow-auto">
            {bestRow ? (
              <>
                <div className="text-3xl font-semibold text-green-600">
                  {bestRow.returnPercent.toFixed(2)}%
                </div>
                <div className="text-sm text-muted-foreground">
                  {bestRow.symbol} · {bestRow.metric.toUpperCase()} · {bestRow.sentiment ? "Sentiment" : "No Sentiment"}
                </div>
                <div className="flex flex-wrap gap-2">
                  <Badge variant="secondary">Final Equity ${bestRow.finalEquity.toLocaleString()}</Badge>
                  <Badge variant="outline">PnL ${bestRow.pnl.toLocaleString()}</Badge>
                </div>
              </>
            ) : (
              <p className="text-sm text-muted-foreground">No result found.</p>
            )}
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Detailed Results</CardTitle>
          <CardDescription>All aggregated RL model outcomes from final comparison results.</CardDescription>
        </CardHeader>
        <CardContent className="overflow-x-auto">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Symbol</TableHead>
                <TableHead>Metric</TableHead>
                <TableHead>Sentiment</TableHead>
                <TableHead className="text-right">Return %</TableHead>
                <TableHead className="text-right">Final Equity</TableHead>
                <TableHead className="text-right">PnL</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {filteredRows.map((row) => (
                <TableRow key={`${row.symbol}-${row.metric}-${row.sentiment}`}> 
                  <TableCell className="font-medium">{row.symbol}</TableCell>
                  <TableCell className="uppercase">{row.metric}</TableCell>
                  <TableCell>{row.sentiment ? "With" : "Without"}</TableCell>
                  <TableCell className={`text-right ${row.returnPercent >= 0 ? "text-green-600" : "text-red-600"}`}>
                    {row.returnPercent.toFixed(2)}%
                  </TableCell>
                  <TableCell className="text-right">${row.finalEquity.toLocaleString()}</TableCell>
                  <TableCell className={`text-right ${row.pnl >= 0 ? "text-green-600" : "text-red-600"}`}>
                    ${row.pnl.toLocaleString()}
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </CardContent>
      </Card>
    </div>
  );
}