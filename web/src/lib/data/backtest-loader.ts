import fs from "fs";
import path from "path";
import Papa from "papaparse";
import {
  BacktestDataPoint,
  BacktestResult,
  ModelComparison,
  ModelPerformanceMetrics,
} from "./types";

// Path to backtest results
const RESULTS_BASE_PATH = process.env.TRADING_BOT_RESULTS_PATH
  ? path.resolve(process.env.TRADING_BOT_RESULTS_PATH)
  : path.join(process.cwd(), "..", "results", "time_series");

const RESULTS_PATH = path.join(RESULTS_BASE_PATH, "dev", "backtesting_results");

interface RawCSVRow {
  date: string;
  y_true: string;
  y_pred: string;
  action: string;
  quantity: string;
  portfolio_num_positions: string;
  portfolio_equity: string;
  portfolio_capital: string;
}

/**
 * Parse a single backtest CSV file
 */
export function parseBacktestCSV(filePath: string): BacktestDataPoint[] {
  const fileContent = fs.readFileSync(filePath, "utf-8");
  const parsed = Papa.parse<RawCSVRow>(fileContent, {
    header: true,
    skipEmptyLines: true,
  });

  return parsed.data.map((row) => ({
    date: row.date,
    yTrue: parseFloat(row.y_true),
    yPred: parseFloat(row.y_pred),
    action: row.action as "BUY" | "SELL" | "HOLD",
    quantity: parseInt(row.quantity, 10),
    portfolioNumPositions: parseInt(row.portfolio_num_positions, 10),
    portfolioEquity: parseFloat(row.portfolio_equity),
    portfolioCapital: parseFloat(row.portfolio_capital),
  }));
}

/**
 * Get all available backtest results
 */
export function getAllBacktestResults(): BacktestResult[] {
  if (!fs.existsSync(RESULTS_PATH)) {
    console.warn(`Results path does not exist: ${RESULTS_PATH}`);
    return [];
  }

  const files = fs.readdirSync(RESULTS_PATH).filter((f) => f.endsWith(".csv"));
  
  return files.map((file) => {
    const filePath = path.join(RESULTS_PATH, file);
    const [modelName, targetVariable] = file.replace(".csv", "").split("_");
    
    return {
      modelName,
      targetVariable,
      data: parseBacktestCSV(filePath),
    };
  });
}

/**
 * Calculate performance metrics from backtest data
 */
export function calculateMetrics(data: BacktestDataPoint[]): ModelPerformanceMetrics {
  if (data.length === 0) {
    return {
      totalReturn: 0,
      annualizedReturn: 0,
      sharpeRatio: 0,
      maxDrawdown: 0,
      winRate: 0,
      totalTrades: 0,
      profitFactor: 0,
      volatility: 0,
    };
  }

  const initialEquity = data[0].portfolioEquity;
  const finalEquity = data[data.length - 1].portfolioEquity;
  
  // Total Return
  const totalReturn = ((finalEquity - initialEquity) / initialEquity) * 100;
  
  // Calculate daily returns
  const dailyReturns: number[] = [];
  for (let i = 1; i < data.length; i++) {
    const dailyReturn =
      (data[i].portfolioEquity - data[i - 1].portfolioEquity) /
      data[i - 1].portfolioEquity;
    dailyReturns.push(dailyReturn);
  }
  
  // Volatility (annualized)
  const avgReturn = dailyReturns.reduce((a, b) => a + b, 0) / dailyReturns.length;
  const variance =
    dailyReturns.reduce((sum, r) => sum + Math.pow(r - avgReturn, 2), 0) /
    dailyReturns.length;
  const dailyVolatility = Math.sqrt(variance);
  const volatility = dailyVolatility * Math.sqrt(252) * 100; // Annualized
  
  // Annualized Return (assuming 252 trading days)
  const tradingDays = data.length;
  const annualizedReturn =
    (Math.pow(finalEquity / initialEquity, 252 / tradingDays) - 1) * 100;
  
  // Sharpe Ratio (assuming 0% risk-free rate for simplicity)
  const sharpeRatio =
    dailyVolatility > 0 ? (avgReturn * 252) / (dailyVolatility * Math.sqrt(252)) : 0;
  
  // Max Drawdown
  let peak = data[0].portfolioEquity;
  let maxDrawdown = 0;
  for (const point of data) {
    if (point.portfolioEquity > peak) {
      peak = point.portfolioEquity;
    }
    const drawdown = ((peak - point.portfolioEquity) / peak) * 100;
    if (drawdown > maxDrawdown) {
      maxDrawdown = drawdown;
    }
  }
  
  // Trade statistics
  const trades = data.filter((d) => d.action !== "HOLD");
  const totalTrades = trades.length;
  
  // Win rate (simplified: compare prediction direction with actual movement)
  let wins = 0;
  let grossProfit = 0;
  let grossLoss = 0;
  
  for (let i = 1; i < data.length; i++) {
    const prevEquity = data[i - 1].portfolioEquity;
    const currEquity = data[i].portfolioEquity;
    const pnl = currEquity - prevEquity;
    
    if (data[i - 1].action !== "HOLD") {
      if (pnl > 0) {
        wins++;
        grossProfit += pnl;
      } else {
        grossLoss += Math.abs(pnl);
      }
    }
  }
  
  const winRate = totalTrades > 0 ? (wins / totalTrades) * 100 : 0;
  const profitFactor = grossLoss > 0 ? grossProfit / grossLoss : grossProfit > 0 ? Infinity : 0;
  
  return {
    totalReturn,
    annualizedReturn,
    sharpeRatio,
    maxDrawdown,
    winRate,
    totalTrades,
    profitFactor,
    volatility,
  };
}

/**
 * Get model comparison data for all models
 */
export function getModelComparisons(): ModelComparison[] {
  const results = getAllBacktestResults();
  
  return results.map((result) => ({
    modelName: result.modelName,
    metrics: calculateMetrics(result.data),
    equityCurve: result.data.map((d) => ({
      date: d.date.split(" ")[0], // Just the date part
      equity: d.portfolioEquity,
    })),
  }));
}

/**
 * Get a specific model's backtest result
 */
export function getBacktestResult(modelName: string): BacktestResult | null {
  const results = getAllBacktestResults();
  return results.find((r) => r.modelName.toLowerCase() === modelName.toLowerCase()) || null;
}
