// Types for backtest results parsed from CSV files

export interface BacktestDataPoint {
  date: string;
  yTrue: number;
  yPred: number;
  action: "BUY" | "SELL" | "HOLD";
  quantity: number;
  portfolioNumPositions: number;
  portfolioEquity: number;
  portfolioCapital: number;
}

export interface BacktestResult {
  modelName: string;
  targetVariable: string;
  data: BacktestDataPoint[];
}

export interface ModelComparison {
  modelName: string;
  metrics: ModelPerformanceMetrics;
  equityCurve: { date: string; equity: number }[];
}

export interface ModelPerformanceMetrics {
  totalReturn: number;
  annualizedReturn: number;
  sharpeRatio: number;
  maxDrawdown: number;
  winRate: number;
  totalTrades: number;
  profitFactor: number;
  volatility: number;
}

export interface FinalComparisonRow {
  symbol: string;
  startCapital: number;
  returnPercent: number;
  finalEquity: number;
  pnl: number;
  sentiment: boolean;
  metric: string;
  modelPath: string;
}

export interface ModelComparisonRow {
  symbol: string;
  model: string;
  horizon: number;
  mae: number;
  mse: number;
  rmse: number;
  nrmse: number;
  da: number;
  sharpeLong: number;
  sharpeLongShort: number;
  mase: number;
}

export interface DailyLogSummary {
  symbol: string;
  sentiment: boolean;
  metric: string;
  modelPath: string;
  startEquity: number;
  endEquity: number;
  totalReturn: number;
  maxDrawdown: number;
  volatility: number;
  winRate: number;
  totalTrades: number;
  avgPosition: number;
  totalTransactionCost: number;
  equityCurve: { day: number; equity: number }[];
  priceCurve: { day: number; price: number }[];
  actionCounts: { buy: number; sell: number; hold: number };
}

export interface PortfolioState {
  symbol: string;
  equity: number;
  capital: number;
  positions: number;
  currentPrice: number;
  dailyPnL: number;
  dailyPnLPercent: number;
  totalPnL: number;
  totalPnLPercent: number;
}

export interface LivePerformanceData {
  portfolio: PortfolioState;
  recentTrades: {
    date: string;
    action: string;
    price: number;
    prediction: number;
    quantity: number;
  }[];
  equityHistory: { date: string; equity: number }[];
  predictions: { date: string; predicted: number; actual: number | null }[];
}
