import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import {
  getDailyLogSummaries,
  getFinalComparisonResults,
  getModelComparisonResults,
} from "@/lib/data";
import { FinalComparisonExplorer } from "@/components/results/final-comparison-explorer";
import { ModelComparisonExplorer } from "@/components/results/model-comparison-explorer";
import { DailyLogExplorer } from "@/components/results/daily-log-explorer";

export const dynamic = "force-dynamic";

/**
 * Renders a statistical results page, providing a consolidated view of forecast accuracy,
 * reinforcement learning performance, and risk-adjusted behavior. Includes detailed sections
 * for symbol coverage, best return metrics, reward metrics, and sentiment impact.
 * Additionally, tabs are provided for exploring reinforcement learning summaries,
 * forecasting models, and daily logs in depth.
 *
 * @return {JSX.Element} A JSX element containing the statistical results page layout,
 * including summary cards, tabs for detailed exploration, and actionable insights
 * based on the provided data.
 */
export default function StatisticalResultsPage() {
  const finalRows = getFinalComparisonResults();
  const modelRows = getModelComparisonResults();
  const logSummaries = getDailyLogSummaries();

  const hasData = finalRows.length > 0 || modelRows.length > 0 || logSummaries.length > 0;

  const sortedFinal = [...finalRows].sort((a, b) => b.returnPercent - a.returnPercent);
  const bestRun = sortedFinal[0];
  const uniqueSymbols = new Set(finalRows.map((row) => row.symbol));

  const avgReturn = finalRows.length
    ? finalRows.reduce((sum, row) => sum + row.returnPercent, 0) / finalRows.length
    : 0;

  const returnsByMetric = new Map<string, { total: number; count: number }>();
  finalRows.forEach((row) => {
    const entry = returnsByMetric.get(row.metric) ?? { total: 0, count: 0 };
    returnsByMetric.set(row.metric, {
      total: entry.total + row.returnPercent,
      count: entry.count + 1,
    });
  });
  const bestMetric = Array.from(returnsByMetric.entries())
    .map(([metric, values]) => ({
      metric,
      avg: values.total / values.count,
    }))
    .sort((a, b) => b.avg - a.avg)[0];

  const sentimentDeltas: number[] = [];
  const sentimentMap = new Map<string, { with?: number; without?: number }>();
  finalRows.forEach((row) => {
    const key = `${row.symbol}-${row.metric}`;
    const entry = sentimentMap.get(key) ?? {};
    if (row.sentiment) {
      entry.with = row.returnPercent;
    } else {
      entry.without = row.returnPercent;
    }
    sentimentMap.set(key, entry);
  });
  sentimentMap.forEach((entry) => {
    if (entry.with !== undefined && entry.without !== undefined) {
      sentimentDeltas.push(entry.with - entry.without);
    }
  });
  const avgSentimentDelta = sentimentDeltas.length
    ? sentimentDeltas.reduce((sum, value) => sum + value, 0) / sentimentDeltas.length
    : 0;

  return (
    <div className="space-y-8">
      <div className="space-y-2">
        <h1 className="text-3xl font-bold tracking-tight">Statistical Results</h1>
        <p className="text-muted-foreground">
          A consolidated view of forecast accuracy, RL performance, and risk-adjusted behavior.
        </p>
        <p className="text-xs text-muted-foreground">
          Average return across runs: {avgReturn.toFixed(2)}%
        </p>
      </div>

      {!hasData && (
        <Card>
          <CardHeader>
            <CardTitle>No Results Found</CardTitle>
            <CardDescription>
              The dashboard could not locate the report outputs in the results directory.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <div className="text-sm text-muted-foreground space-y-2">
              <p>Expected location (relative to the repo root):</p>
              <p className="font-mono text-xs">results/time_series/report</p>
              <p>Generate the report outputs to populate the dashboard.</p>
            </div>
          </CardContent>
        </Card>
      )}

      <div className="grid gap-4 lg:grid-cols-4">
        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="text-sm font-medium">Symbols Covered</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold">{uniqueSymbols.size}</div>
            <p className="text-xs text-muted-foreground">Multi-asset evaluation</p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="text-sm font-medium">Best Return</CardTitle>
          </CardHeader>
          <CardContent>
            <div className={`text-2xl font-bold ${bestRun && bestRun.returnPercent >= 0 ? "text-green-600" : "text-muted-foreground"}`}>
              {bestRun ? `${bestRun.returnPercent.toFixed(2)}%` : "N/A"}
            </div>
            <p className="text-xs text-muted-foreground">
              {bestRun ? `${bestRun.symbol} · ${bestRun.metric.toUpperCase()} · ${bestRun.sentiment ? "Sentiment" : "No Sentiment"}` : "Top scenario"}
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="text-sm font-medium">Best Reward Metric</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold uppercase">{bestMetric?.metric ?? "N/A"}</div>
            <p className="text-xs text-muted-foreground">
              Avg return {bestMetric ? `${bestMetric.avg.toFixed(1)}%` : "N/A"}
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="text-sm font-medium">Sentiment Impact</CardTitle>
          </CardHeader>
          <CardContent>
            <div className={`text-2xl font-bold ${avgSentimentDelta >= 0 ? "text-green-600" : "text-red-600"}`}>
              {avgSentimentDelta.toFixed(2)}%
            </div>
            <p className="text-xs text-muted-foreground">Avg return delta (with - without)</p>
          </CardContent>
        </Card>
      </div>

      <Tabs defaultValue="summary" className="space-y-4">
        <TabsList className="w-full max-w-full overflow-x-auto">
          <TabsTrigger value="summary" className="whitespace-nowrap text-[11px] sm:text-xs lg:text-sm">
            RL Summary
          </TabsTrigger>
          <TabsTrigger value="forecast" className="whitespace-nowrap text-[11px] sm:text-xs lg:text-sm">
            Forecasting Models
          </TabsTrigger>
          <TabsTrigger value="daily" className="whitespace-nowrap text-[11px] sm:text-xs lg:text-sm">
            Daily Log Deep Dive
          </TabsTrigger>
        </TabsList>

        <TabsContent value="summary" className="space-y-4">
          <FinalComparisonExplorer rows={finalRows} />
        </TabsContent>

        <TabsContent value="forecast" className="space-y-4">
          <ModelComparisonExplorer rows={modelRows} />
        </TabsContent>

        <TabsContent value="daily" className="space-y-4">
          <DailyLogExplorer summaries={logSummaries} />
        </TabsContent>
      </Tabs>
    </div>
  );
}