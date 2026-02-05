"use client";

import { useState } from "react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Separator } from "@/components/ui/separator";
import { Settings, AlertCircle, CheckCircle } from "lucide-react";

/**
 * A React component representing the settings page for configuring a trading bot.
 *
 * This page allows users to adjust trading parameters, view connection statuses,
 * and inspect current trading strategy settings. It includes sections for risk tolerance,
 * initial capital, API connections, and read-only strategy parameters.
 *
 * @return {JSX.Element} The JSX element representing the entire settings page layout.
 */
export default function SettingsPage() {
  const [riskPreference, setRiskPreference] = useState<"conservative" | "moderate" | "aggressive">("moderate");
  const [initialCapital, setInitialCapital] = useState(10000);
  
  // Mock connection status
  const alpacaConnected = true;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-3xl font-bold tracking-tight">Settings</h1>
        <p className="text-muted-foreground mt-2">
          Configure your trading bot parameters and connections
        </p>
      </div>

      <div className="grid gap-6 md:grid-cols-2">
        {/* Risk Configuration */}
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Settings className="h-5 w-5" />
              Trading Configuration
            </CardTitle>
            <CardDescription>
              Adjust your risk tolerance and capital settings
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-6">
            <div className="space-y-2">
              <label className="text-sm font-medium">Risk Tolerance</label>
              <select
                value={riskPreference}
                onChange={(e) => setRiskPreference(e.target.value as "conservative" | "moderate" | "aggressive")}
                className="w-full rounded-md border bg-background px-3 py-2 text-sm"
              >
                <option value="conservative">Conservative</option>
                <option value="moderate">Moderate</option>
                <option value="aggressive">Aggressive</option>
              </select>
              <p className="text-xs text-muted-foreground">
                {riskPreference === "conservative"
                  ? "Conservative: Lower risk, potentially lower returns"
                  : riskPreference === "moderate"
                  ? "Moderate: Balanced risk and return profile"
                  : "Aggressive: Higher risk for potentially higher returns"}
              </p>
            </div>

            <Separator />

            <div className="space-y-2">
              <label className="text-sm font-medium">Initial Capital ($)</label>
              <input
                type="number"
                value={initialCapital}
                onChange={(e) => setInitialCapital(parseInt(e.target.value) || 0)}
                className="w-full rounded-md border px-3 py-2 text-sm"
              />
              <p className="text-xs text-muted-foreground">
                Starting capital for backtesting and live trading
              </p>
            </div>

            <Separator />

            <div className="space-y-2">
              <label className="text-sm font-medium">Selected Asset</label>
              <div className="flex items-center gap-2">
                <Badge variant="outline" className="text-lg py-1 px-3">
                  AAPL
                </Badge>
                <span className="text-sm text-muted-foreground">
                  (Multi-asset coming in v2)
                </span>
              </div>
            </div>

            <Button className="w-full">Save Configuration</Button>
          </CardContent>
        </Card>

        {/* Connection Status */}
        <Card>
          <CardHeader>
            <CardTitle>Connections</CardTitle>
            <CardDescription>
              API connections and service status
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="flex items-center justify-between p-3 rounded-lg bg-muted">
              <div className="flex items-center gap-3">
                {alpacaConnected ? (
                  <CheckCircle className="h-5 w-5 text-green-600" />
                ) : (
                  <AlertCircle className="h-5 w-5 text-red-600" />
                )}
                <div>
                  <p className="font-medium">Alpaca Trading API</p>
                  <p className="text-xs text-muted-foreground">
                    Paper trading account
                  </p>
                </div>
              </div>
              <Badge variant={alpacaConnected ? "default" : "destructive"}>
                {alpacaConnected ? "Connected" : "Disconnected"}
              </Badge>
            </div>

            <div className="flex items-center justify-between p-3 rounded-lg bg-muted">
              <div className="flex items-center gap-3">
                <CheckCircle className="h-5 w-5 text-green-600" />
                <div>
                  <p className="font-medium">Local Database</p>
                  <p className="text-xs text-muted-foreground">
                    SQLite for trade history
                  </p>
                </div>
              </div>
              <Badge variant="default">Ready</Badge>
            </div>

            <div className="flex items-center justify-between p-3 rounded-lg bg-muted">
              <div className="flex items-center gap-3">
                <CheckCircle className="h-5 w-5 text-green-600" />
                <div>
                  <p className="font-medium">ML Model</p>
                  <p className="text-xs text-muted-foreground">
                    ARIMA forecasting model
                  </p>
                </div>
              </div>
              <Badge variant="default">Loaded</Badge>
            </div>
          </CardContent>
        </Card>

        {/* Model Configuration */}
        <Card className="md:col-span-2">
          <CardHeader>
            <CardTitle>Trading Strategy</CardTitle>
            <CardDescription>
              Current strategy parameters (read-only)
            </CardDescription>
          </CardHeader>
          <CardContent>
            <div className="grid gap-4 md:grid-cols-4">
              <div className="p-4 rounded-lg bg-muted">
                <p className="text-sm text-muted-foreground">Buy Threshold</p>
                <p className="text-2xl font-bold">1.005</p>
                <p className="text-xs text-muted-foreground">
                  Prediction must be 0.5% above current price
                </p>
              </div>
              <div className="p-4 rounded-lg bg-muted">
                <p className="text-sm text-muted-foreground">Sell Threshold</p>
                <p className="text-2xl font-bold">0.995</p>
                <p className="text-xs text-muted-foreground">
                  Prediction must be 0.5% below current price
                </p>
              </div>
              <div className="p-4 rounded-lg bg-muted">
                <p className="text-sm text-muted-foreground">Trading Fees</p>
                <p className="text-2xl font-bold">0.1%</p>
                <p className="text-xs text-muted-foreground">
                  Per-trade fee simulation
                </p>
              </div>
              <div className="p-4 rounded-lg bg-muted">
                <p className="text-sm text-muted-foreground">Slippage</p>
                <p className="text-2xl font-bold">0.05%</p>
                <p className="text-xs text-muted-foreground">
                  Execution price difference
                </p>
              </div>
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
