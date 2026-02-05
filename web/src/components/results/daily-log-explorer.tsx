"use client";

import { useMemo, useState } from "react";
import { Line, LineChart, CartesianGrid, XAxis, YAxis } from "recharts";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Badge } from "@/components/ui/badge";
import { ChartContainer, ChartTooltip, ChartTooltipContent, ChartConfig } from "@/components/ui/chart";
import { DailyLogSummary } from "@/lib/data/types";

interface DailyLogExplorerProps {
  summaries: DailyLogSummary[];
}

const currencyFormatter = (value: number) => {
  const abs = Math.abs(value);
  if (abs >= 1_000_000) return `$${(value / 1_000_000).toFixed(2)}M`;
  if (abs >= 1_000) return `$${(value / 1_000).toFixed(1)}k`;
  return `$${value.toFixed(0)}`;
};

export function DailyLogExplorer({ summaries }: DailyLogExplorerProps) {
  const symbols = useMemo(
    () => Array.from(new Set(summaries.map((row) => row.symbol))).sort(),
    [summaries]
  );
  const metrics = useMemo(
    () => Array.from(new Set(summaries.map((row) => row.metric))).sort(),
    [summaries]
  );

  const [selectedSymbol, setSelectedSymbol] = useState<string>(symbols[0] ?? "");
  const [selectedMetric, setSelectedMetric] = useState<string>(metrics[0] ?? "profit");
  const [selectedSentiment, setSelectedSentiment] = useState<string>("With");

  const filteredSummaries = useMemo(() => {
    return summaries.filter((summary) => {
      const matchSymbol = summary.symbol === selectedSymbol;
      const matchMetric = summary.metric === selectedMetric;
      const matchSentiment =
        (selectedSentiment === "With" && summary.sentiment) ||
        (selectedSentiment === "Without" && !summary.sentiment);
      return matchSymbol && matchMetric && matchSentiment;
    });
  }, [selectedMetric, selectedSentiment, selectedSymbol, summaries]);

  const selectedSummary = filteredSummaries[0];

  const chartConfig = {
    equity: {
      label: "Equity",
      color: "var(--chart-1)",
    },
    price: {
      label: "Share Price",
      color: "var(--chart-4)",
    },
  } satisfies ChartConfig;

  const equityCurve = selectedSummary?.equityCurve ?? [];
  const priceCurve = selectedSummary?.priceCurve ?? [];
  const chartData = equityCurve.map((point) => {
    const pricePoint = priceCurve.find((price) => price.day === point.day);
    return {
      day: point.day,
      equity: point.equity,
      price: pricePoint?.price ?? null,
    };
  });

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader>
          <CardTitle>Daily Log Diagnostics</CardTitle>
          <CardDescription>
            Explore how the RL agent allocated capital day-by-day during backtests.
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
              <span className="text-muted-foreground">Reward Metric</span>
              <select
                className="h-9 w-full rounded-md border border-input bg-background px-3 text-sm"
                value={selectedMetric}
                onChange={(event) => setSelectedMetric(event.target.value)}
              >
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
            <CardTitle>Equity Curve</CardTitle>
            <CardDescription>
              Capital evolution across the backtest period for the selected configuration.
            </CardDescription>
          </CardHeader>
          <CardContent className="max-h-[420px] overflow-auto">
            {equityCurve.length > 0 ? (
              <div className="min-w-[520px]">
                <ChartContainer config={chartConfig} className="h-80 w-full">
                  <LineChart data={chartData} margin={{ left: 8, right: 24, bottom: 24 }}>
                    <CartesianGrid strokeDasharray="3 3" vertical={false} />
                    <XAxis
                      dataKey="day"
                      tickLine={false}
                      axisLine={false}
                      fontSize={12}
                      label={{ value: "Day", position: "bottom", offset: 10 }}
                    />
                    <YAxis
                      yAxisId="left"
                      tickLine={false}
                      axisLine={false}
                      fontSize={12}
                      tickFormatter={currencyFormatter}
                      label={{
                        value: "Equity ($)",
                        angle: -90,
                        position: "insideLeft",
                        offset: 0,
                      }}
                    />
                    <YAxis
                      yAxisId="right"
                      orientation="right"
                      tickLine={false}
                      axisLine={false}
                      fontSize={12}
                      tickFormatter={currencyFormatter}
                      label={{
                        value: "Share Price ($)",
                        angle: 90,
                        position: "insideRight",
                        offset: 0,
                      }}
                    />
                    <ChartTooltip
                      content={<ChartTooltipContent />}
                      formatter={(value: number, name: string) => [
                        currencyFormatter(value),
                        name === "price" ? "Share Price" : "Equity",
                      ]}
                      labelFormatter={(label) => `Day ${label}`}
                    />
                    <Line
                      type="monotone"
                      dataKey="equity"
                      yAxisId="left"
                      stroke="var(--chart-1)"
                      strokeWidth={2}
                      dot={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="price"
                      yAxisId="right"
                      stroke="var(--chart-4)"
                      strokeWidth={2}
                      dot={false}
                    />
                  </LineChart>
                </ChartContainer>
              </div>
            ) : (
              <p className="text-sm text-muted-foreground">No equity curve available.</p>
            )}
          </CardContent>
        </Card>

        <Card className="min-w-0 overflow-hidden">
          <CardHeader>
            <CardTitle>Run Summary</CardTitle>
            <CardDescription>Behavioral and risk diagnostics.</CardDescription>
          </CardHeader>
          <CardContent className="max-h-[420px] space-y-3 overflow-auto">
            {selectedSummary ? (
              <>
                <div className="text-3xl font-semibold text-green-600">
                  {selectedSummary.totalReturn.toFixed(2)}%
                </div>
                <div className="text-sm text-muted-foreground">Total return</div>
                <div className="flex flex-wrap gap-2">
                  <Badge variant="secondary">Drawdown {selectedSummary.maxDrawdown.toFixed(2)}%</Badge>
                  <Badge variant="outline">Volatility {selectedSummary.volatility.toFixed(2)}%</Badge>
                  <Badge variant="outline">Win Rate {selectedSummary.winRate.toFixed(1)}%</Badge>
                </div>
                <div className="grid gap-2 text-xs text-muted-foreground">
                  <div>Trades: {selectedSummary.totalTrades}</div>
                  <div>Avg Exposure: {selectedSummary.avgPosition.toFixed(1)}%</div>
                  <div>Transaction Cost: {currencyFormatter(selectedSummary.totalTransactionCost)}</div>
                  <div>
                    Actions: Buy {selectedSummary.actionCounts.buy} · Sell {selectedSummary.actionCounts.sell} · Hold {selectedSummary.actionCounts.hold}
                  </div>
                </div>
              </>
            ) : (
              <p className="text-sm text-muted-foreground">No run selected.</p>
            )}
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader>
          <CardTitle>All Daily Log Summaries</CardTitle>
          <CardDescription>Compare risk profiles and trading behavior across runs.</CardDescription>
        </CardHeader>
        <CardContent className="overflow-x-auto">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Symbol</TableHead>
                <TableHead>Metric</TableHead>
                <TableHead>Sentiment</TableHead>
                <TableHead className="text-right">Return %</TableHead>
                <TableHead className="text-right">Max Drawdown</TableHead>
                <TableHead className="text-right">Volatility</TableHead>
                <TableHead className="text-right">Trades</TableHead>
                <TableHead className="text-right">Avg Exposure</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {summaries.map((summary) => (
                <TableRow key={`${summary.symbol}-${summary.metric}-${summary.sentiment}`}> 
                  <TableCell className="font-medium">{summary.symbol}</TableCell>
                  <TableCell className="uppercase">{summary.metric}</TableCell>
                  <TableCell>{summary.sentiment ? "With" : "Without"}</TableCell>
                  <TableCell className={`text-right ${summary.totalReturn >= 0 ? "text-green-600" : "text-red-600"}`}>
                    {summary.totalReturn.toFixed(2)}%
                  </TableCell>
                  <TableCell className="text-right">{summary.maxDrawdown.toFixed(2)}%</TableCell>
                  <TableCell className="text-right">{summary.volatility.toFixed(2)}%</TableCell>
                  <TableCell className="text-right">{summary.totalTrades}</TableCell>
                  <TableCell className="text-right">{summary.avgPosition.toFixed(1)}%</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </CardContent>
      </Card>
    </div>
  );
}