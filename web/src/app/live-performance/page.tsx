"use client";

import { useState } from "react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { TrendingUp, TrendingDown, Wallet, BarChart3, Activity } from "lucide-react";
import { EquityChart } from "@/components/charts/equity-chart";
import { PredictionChart } from "@/components/charts/prediction-chart";
import type { LivePerformanceData } from "@/lib/data/types";

const emptyState: LivePerformanceData = {
  portfolio: {
    symbol: "NVDA",
    equity: 0,
    capital: 0,
    positions: 0,
    currentPrice: 0,
    dailyPnL: 0,
    dailyPnLPercent: 0,
    totalPnL: 0,
    totalPnLPercent: 0,
  },
  recentTrades: [],
  equityHistory: [],
  predictions: [],
};

/**
 * Renders the LivePerformancePage component which displays an overview of live portfolio data,
 * including performance metrics, equity charts, predictions, and recent trading activity.
 * This page is designed for real-time monitoring and analysis of trading activity.
 *
 * @return {JSX.Element} The rendered LivePerformancePage component containing portfolio insights,
 *                       performance metrics, charts, and recent trades table.
 */
export default function LivePerformancePage() {
  const [data, setData] = useState<LivePerformanceData>(emptyState);
  const [loading, setLoading] = useState(true);

  // Live performance data is disabled for now.

  const { portfolio, recentTrades, equityHistory, predictions } = data;
  const isPositive = portfolio.dailyPnL >= 0;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-3xl font-bold tracking-tight">Live Performance</h1>
        <p className="text-muted-foreground mt-2">
          {loading ? (
            <>
              Loading live data...{" "}
              <a
                href="https://app.alpaca.markets/dashboard/overview"
                target="_blank"
                rel="noreferrer"
                className="underline underline-offset-4"
              >
                See on https://app.alpaca.markets
              </a>
            </>
          ) : (
            "Real-time portfolio monitoring and trading activity"
          )}
        </p>
      </div>

      {/* Portfolio Overview Cards */}
      <div className="grid gap-4 md:grid-cols-4">
        <Card>
          <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
            <CardTitle className="text-sm font-medium">Portfolio Value</CardTitle>
            <Wallet className="h-4 w-4 text-muted-foreground" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold">${portfolio.equity.toLocaleString()}</div>
            <p className="text-xs text-muted-foreground">
              {portfolio.positions} position(s) held
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
            <CardTitle className="text-sm font-medium">Daily P&L</CardTitle>
            {isPositive ? (
              <TrendingUp className="h-4 w-4 text-green-600" />
            ) : (
              <TrendingDown className="h-4 w-4 text-red-600" />
            )}
          </CardHeader>
          <CardContent>
            <div className={`text-2xl font-bold ${isPositive ? "text-green-600" : "text-red-600"}`}>
              {isPositive ? "+" : ""}${portfolio.dailyPnL.toLocaleString()}
            </div>
            <p className={`text-xs ${isPositive ? "text-green-600" : "text-red-600"}`}>
              {isPositive ? "+" : ""}{portfolio.dailyPnLPercent.toFixed(2)}% today
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
            <CardTitle className="text-sm font-medium">Total P&L</CardTitle>
            <BarChart3 className="h-4 w-4 text-muted-foreground" />
          </CardHeader>
          <CardContent>
            <div className={`text-2xl font-bold ${portfolio.totalPnL >= 0 ? "text-green-600" : "text-red-600"}`}>
              {portfolio.totalPnL >= 0 ? "+" : ""}${portfolio.totalPnL.toLocaleString()}
            </div>
            <p className={`text-xs ${portfolio.totalPnL >= 0 ? "text-green-600" : "text-red-600"}`}>
              {portfolio.totalPnL >= 0 ? "+" : ""}{portfolio.totalPnLPercent.toFixed(2)}% all time
            </p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
            <CardTitle className="text-sm font-medium">{portfolio.symbol} Price</CardTitle>
            <Activity className="h-4 w-4 text-muted-foreground" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold">${portfolio.currentPrice.toLocaleString()}</div>
            <p className="text-xs text-muted-foreground">
              Last updated: just now
            </p>
          </CardContent>
        </Card>
      </div>

      {/* Charts Row */}
      <div className="grid gap-4 md:grid-cols-2">
        <Card className="min-w-0 overflow-hidden">
          <CardHeader>
            <CardTitle>Portfolio Equity</CardTitle>
            <CardDescription>Your portfolio value over time</CardDescription>
          </CardHeader>
          <CardContent className="max-h-[420px] overflow-auto">
            <EquityChart data={equityHistory} />
          </CardContent>
        </Card>

        <Card className="min-w-0 overflow-hidden">
          <CardHeader>
            <CardTitle>Model Predictions vs Actual</CardTitle>
            <CardDescription>How accurate are our predictions?</CardDescription>
          </CardHeader>
          <CardContent className="max-h-[420px] overflow-auto">
            <PredictionChart data={predictions} />
          </CardContent>
        </Card>
      </div>

      {/* Recent Trades Table */}
      <Card>
        <CardHeader>
          <CardTitle>Recent Trading Activity</CardTitle>
          <CardDescription>Latest trades executed by the bot</CardDescription>
        </CardHeader>
        <CardContent>
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Date</TableHead>
                <TableHead>Action</TableHead>
                <TableHead>Price</TableHead>
                <TableHead>Prediction</TableHead>
                <TableHead>Quantity</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
                {recentTrades.length === 0 ? (
                  <TableRow>
                    <TableCell colSpan={5} className="text-center text-muted-foreground">
                      No trades logged yet.
                    </TableCell>
                  </TableRow>
                ) : (
                  recentTrades.map((trade, index) => (
                    <TableRow key={`${trade.date}-${index}`}>
                      <TableCell className="font-medium">{trade.date}</TableCell>
                      <TableCell>
                        <Badge
                          variant={
                            trade.action === "BUY"
                              ? "default"
                              : trade.action === "SELL"
                              ? "destructive"
                              : "secondary"
                          }
                        >
                          {trade.action}
                        </Badge>
                      </TableCell>
                      <TableCell>${trade.price.toFixed(2)}</TableCell>
                      <TableCell>${trade.prediction.toFixed(2)}</TableCell>
                      <TableCell>{trade.quantity}</TableCell>
                    </TableRow>
                  ))
                )}
            </TableBody>
          </Table>
        </CardContent>
      </Card>
    </div>
  );
}
