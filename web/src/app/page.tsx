import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Separator } from "@/components/ui/separator";
import Link from "next/link";
import { ArrowRight, BarChart3, TrendingUp } from "lucide-react";

/**
 * Renders the HomePage component that serves as the main dashboard for the Trading Bot project.
 * It includes an introduction, project overview, experimental findings, live monitoring, and statistical results.
 *
 * @return {JSX.Element} The HomePage component containing multiple sections such as project details,
 * key insights, live performance dashboard link, and statistical analysis overview.
 */
export default function HomePage() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-3xl font-bold tracking-tight">Trading Bot Dashboard</h1>
        <p className="text-muted-foreground mt-2">
          Autonomous trading powered by time series forecasting models and sentiment analysis of financial news.
        </p>
      </div>

      <Card>
        <CardHeader>
          <CardTitle>About This Project</CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          <p className="text-muted-foreground">
            This trading bot is a university research project for the DSAI course. 
            It uses time series forecasting models and sentiment analysis of financial news to make autonomous trading decisions 
            on the Alpaca paper trading platform.
          </p>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Executive Interpretation</CardTitle>
          <CardDescription>Key findings derived from the experimental report.</CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="grid gap-4 lg:grid-cols-3">
            <div className="space-y-2">
              <h3 className="text-sm font-semibold">Outperformance vs Buy-and-Hold</h3>
              <p className="text-sm text-muted-foreground">
                The RL agent consistently outperforms buy-and-hold, especially on high volatility symbols like MSTR and BA.
              </p>
            </div>
            <div className="space-y-2">
              <h3 className="text-sm font-semibold">Reward Metric Matters</h3>
              <p className="text-sm text-muted-foreground">
                Sortino reward is most stable for defensive names (MSFT, KO, GLD), while Profit excels on high-beta names like NVDA and MSTR.
              </p>
            </div>
            <div className="space-y-2">
              <h3 className="text-sm font-semibold">Sentiment Stabilizes</h3>
              <p className="text-sm text-muted-foreground">
                Sentiment features smooth returns for lower volatility assets but can dampen performance on momentum-heavy stocks.
              </p>
            </div>
          </div>

          <Separator />

          <div className="grid gap-4 lg:grid-cols-[1.2fr_1fr]">
            <div className="space-y-2">
              <h3 className="text-sm font-semibold">Narrative Summary</h3>
              <p className="text-sm text-muted-foreground">
                The hybrid Chronos + FinBERT + RL system shows measurable alpha in volatile regimes. It excels at controlling drawdowns
                while maintaining exposure during stable uptrends. Sentiment improves stability for conservative assets, while pure price
                signals dominate in speculative names (e.g., NVDA, MSTR).
              </p>
            </div>
            <div className="space-y-2">
              <h3 className="text-sm font-semibold">Caveats & Checks</h3>
              <ul className="text-sm text-muted-foreground list-disc pl-4 space-y-1">
                <li>Extreme returns (e.g., MSTR) should be revalidated for data leakage or test overlap.</li>
                <li>Sentiment lag can hurt performance in hype-driven rallies.</li>
                <li>Reward selection changes the risk profile more than the forecast model choice.</li>
              </ul>
            </div>
          </div>
        </CardContent>
      </Card>

      <div className="grid gap-4 md:grid-cols-2">
        <Card className="hover:border-primary/50 transition-colors">
          <CardHeader>
            <div className="flex items-center gap-2">
              <TrendingUp className="h-5 w-5 text-green-600" />
              <CardTitle>Live Performance</CardTitle>
            </div>
            <CardDescription>
              Monitor your portfolio in real-time. Track positions, P&L, and recent trades.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <Link href="/live-performance">
              <Button className="w-full">
                View Live Dashboard
                <ArrowRight className="ml-2 h-4 w-4" />
              </Button>
            </Link>
          </CardContent>
        </Card>

        <Card className="hover:border-primary/50 transition-colors">
          <CardHeader>
            <div className="flex items-center gap-2">
              <BarChart3 className="h-5 w-5 text-blue-600" />
              <CardTitle>Statistical Results</CardTitle>
            </div>
            <CardDescription>
              Compare model performance, view backtesting results, and understand why our model works.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <Link href="/statistical-results">
              <Button variant="outline" className="w-full">
                View Analysis
                <ArrowRight className="ml-2 h-4 w-4" />
              </Button>
            </Link>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
