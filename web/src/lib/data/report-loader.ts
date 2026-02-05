import fs from "fs";
import path from "path";
import Papa from "papaparse";
import {
  DailyLogSummary,
  FinalComparisonRow,
  ModelComparisonRow,
} from "./types";

const RESULTS_BASE_PATH = process.env.TRADING_BOT_RESULTS_PATH
  ? path.resolve(process.env.TRADING_BOT_RESULTS_PATH)
  : path.join(process.cwd(), "..", "results", "time_series");

const REPORT_PATH = path.join(RESULTS_BASE_PATH, "report");

const FINAL_COMPARISON_PATH = path.join(
  REPORT_PATH,
  "final_comparison_results.csv"
);

const MODEL_COMPARISON_PATH = path.join(
  REPORT_PATH,
  "compare_models",
  "model_comparison.csv"
);

const RL_MODELS_PATH = path.join(REPORT_PATH, "rl_models");

interface RawFinalComparisonRow {
  Symbol: string;
  "Start Capital": string;
  "Return %": string;
  "Final Equity": string;
  PnL: string;
  Sentiment: string;
  Metric: string;
  "Model Path": string;
}

interface RawModelComparisonRow {
  "": string;
  Symbol: string;
  Model: string;
  H: string;
  mae: string;
  mse: string;
  rmse: string;
  nrmse: string;
  DA: string;
  sharpe_long: string;
  sharpe_long_short: string;
  mase: string;
}

interface RawDailyLogRow {
  day: string;
  action: string;
  price: string;
  next_price: string;
  position: string;
  cash: string;
  shares: string;
  executed_shares: string;
  transaction_cost: string;
  total_cost: string;
  equity: string;
}

const toNumber = (value: string) => {
  const parsed = Number.parseFloat(value);
  return Number.isFinite(parsed) ? parsed : 0;
};

const toPercent = (value: string) => {
  const cleaned = value.replace("%", "");
  return toNumber(cleaned);
};

const toBoolean = (value: string) => value.trim().toLowerCase() === "true";

function parseCsvFile<T>(filePath: string): T[] {
  const fileContent = fs.readFileSync(filePath, "utf-8");
  const parsed = Papa.parse<T>(fileContent, {
    header: true,
    skipEmptyLines: true,
  });
  return parsed.data.filter(Boolean);
}

export function getFinalComparisonResults(): FinalComparisonRow[] {
  if (!fs.existsSync(FINAL_COMPARISON_PATH)) {
    console.warn(`Final comparison file missing: ${FINAL_COMPARISON_PATH}`);
    return [];
  }

  const rows = parseCsvFile<RawFinalComparisonRow>(FINAL_COMPARISON_PATH);
  return rows
    .filter((row) => row.Symbol)
    .map((row) => ({
      symbol: row.Symbol.trim(),
      startCapital: toNumber(row["Start Capital"]),
      returnPercent: toNumber(row["Return %"]),
      finalEquity: toNumber(row["Final Equity"]),
      pnl: toNumber(row.PnL),
      sentiment: toBoolean(row.Sentiment),
      metric: row.Metric.trim(),
      modelPath: row["Model Path"],
    }));
}

export function getModelComparisonResults(): ModelComparisonRow[] {
  if (!fs.existsSync(MODEL_COMPARISON_PATH)) {
    console.warn(`Model comparison file missing: ${MODEL_COMPARISON_PATH}`);
    return [];
  }

  const rows = parseCsvFile<RawModelComparisonRow>(MODEL_COMPARISON_PATH);
  return rows
    .filter((row) => row.Symbol && row.Model)
    .map((row) => ({
      symbol: row.Symbol.trim(),
      model: row.Model.trim(),
      horizon: Number.parseInt(row.H, 10),
      mae: toNumber(row.mae),
      mse: toNumber(row.mse),
      rmse: toNumber(row.rmse),
      nrmse: toNumber(row.nrmse),
      da: toPercent(row.DA),
      sharpeLong: toNumber(row.sharpe_long),
      sharpeLongShort: toNumber(row.sharpe_long_short),
      mase: toNumber(row.mase),
    }));
}

function collectDailyLogFiles() {
  if (!fs.existsSync(RL_MODELS_PATH)) {
    return [];
  }

  const sentimentDirs = ["with_sentiment", "no_sentiment"];
  const entries: Array<{
    filePath: string;
    symbol: string;
    sentiment: boolean;
    metric: string;
    modelPath: string;
  }> = [];

  sentimentDirs.forEach((sentimentDir) => {
    const sentimentPath = path.join(RL_MODELS_PATH, sentimentDir);
    if (!fs.existsSync(sentimentPath)) return;

    const metricDirs = fs
      .readdirSync(sentimentPath)
      .filter((entry) => fs.statSync(path.join(sentimentPath, entry)).isDirectory());

    metricDirs.forEach((metric) => {
      const metricPath = path.join(sentimentPath, metric);
      const symbolDirs = fs
        .readdirSync(metricPath)
        .filter((entry) => fs.statSync(path.join(metricPath, entry)).isDirectory());

      symbolDirs.forEach((symbol) => {
        const filePath = path.join(metricPath, symbol, "daily_log_backtest.csv");
        if (!fs.existsSync(filePath)) return;

        entries.push({
          filePath,
          symbol,
          sentiment: sentimentDir === "with_sentiment",
          metric,
          modelPath: path.join("results", "time_series", "report", "rl_models", sentimentDir, metric, symbol),
        });
      });
    });
  });

  return entries;
}

function buildDailyLogSummary(
  entry: ReturnType<typeof collectDailyLogFiles>[number]
): DailyLogSummary | null {
  const rows = parseCsvFile<RawDailyLogRow>(entry.filePath);
  const points = rows
    .filter((row) => row.day !== undefined && row.equity !== undefined)
    .map((row) => ({
      day: Number.parseInt(row.day, 10),
      action: Number.parseInt(row.action, 10),
      position: toNumber(row.position),
      executedShares: toNumber(row.executed_shares),
      transactionCost: toNumber(row.transaction_cost),
      equity: toNumber(row.equity),
      price: toNumber(row.price),
    }))
    .filter((row) => Number.isFinite(row.day) && Number.isFinite(row.equity));

  if (points.length === 0) {
    return null;
  }

  const startEquity = points[0].equity;
  const endEquity = points[points.length - 1].equity;
  const totalReturn = ((endEquity - startEquity) / startEquity) * 100;

  let peak = startEquity;
  let maxDrawdown = 0;
  points.forEach((point) => {
    if (point.equity > peak) peak = point.equity;
    const drawdown = ((peak - point.equity) / peak) * 100;
    if (drawdown > maxDrawdown) maxDrawdown = drawdown;
  });

  const dailyReturns: number[] = [];
  for (let i = 1; i < points.length; i++) {
    const prev = points[i - 1].equity;
    const curr = points[i].equity;
    if (prev !== 0) {
      dailyReturns.push((curr - prev) / prev);
    }
  }
  const avgReturn =
    dailyReturns.length > 0
      ? dailyReturns.reduce((sum, r) => sum + r, 0) / dailyReturns.length
      : 0;
  const variance =
    dailyReturns.length > 0
      ? dailyReturns.reduce((sum, r) => sum + Math.pow(r - avgReturn, 2), 0) /
        dailyReturns.length
      : 0;
  const dailyVolatility = Math.sqrt(variance);
  const volatility = dailyVolatility * Math.sqrt(252) * 100;

  let tradeWins = 0;
  let tradeCount = 0;
  const actionCounts = { buy: 0, sell: 0, hold: 0 };
  let totalTransactionCost = 0;
  let avgPosition = 0;

  points.forEach((point, index) => {
    if (point.action === 1) actionCounts.buy += 1;
    if (point.action === 2) actionCounts.sell += 1;
    if (point.action === 0) actionCounts.hold += 1;

    avgPosition += point.position;
    totalTransactionCost += point.transactionCost;

    const isTrade = Math.abs(point.executedShares) > 0.00001;
    if (isTrade && index > 0) {
      tradeCount += 1;
      const pnl = point.equity - points[index - 1].equity;
      if (pnl > 0) tradeWins += 1;
    }
  });

  const winRate = tradeCount > 0 ? (tradeWins / tradeCount) * 100 : 0;
  avgPosition = (avgPosition / points.length) * 100;

  const maxPoints = 120;
  const step = Math.ceil(points.length / maxPoints);
  const sampledPoints = points.filter(
    (_, index) => index % step === 0 || index === points.length - 1
  );
  const equityCurve = sampledPoints.map((point) => ({
    day: point.day,
    equity: point.equity,
  }));
  const priceCurve = sampledPoints.map((point) => ({
    day: point.day,
    price: point.price,
  }));

  return {
    symbol: entry.symbol,
    sentiment: entry.sentiment,
    metric: entry.metric,
    modelPath: entry.modelPath,
    startEquity,
    endEquity,
    totalReturn,
    maxDrawdown,
    volatility,
    winRate,
    totalTrades: tradeCount,
    avgPosition,
    totalTransactionCost,
    equityCurve,
    priceCurve,
    actionCounts,
  };
}

export function getDailyLogSummaries(): DailyLogSummary[] {
  const files = collectDailyLogFiles();
  return files
    .map((entry) => buildDailyLogSummary(entry))
    .filter((summary): summary is DailyLogSummary => summary !== null);
}