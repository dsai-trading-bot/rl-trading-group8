import { sqliteTable, text, integer, real } from "drizzle-orm/sqlite-core";

// User settings (risk tolerance, etc.)
export const userSettings = sqliteTable("user_settings", {
  id: integer("id").primaryKey({ autoIncrement: true }),
  riskTolerance: real("risk_tolerance").notNull().default(0.5), // 0.0 - 1.0
  initialCapital: real("initial_capital").notNull().default(10000),
  selectedAsset: text("selected_asset").notNull().default("AAPL"),
  createdAt: integer("created_at", { mode: "timestamp" }).$defaultFn(() => new Date()),
  updatedAt: integer("updated_at", { mode: "timestamp" }).$defaultFn(() => new Date()),
});

// Trade history for live trading
export const trades = sqliteTable("trades", {
  id: integer("id").primaryKey({ autoIncrement: true }),
  symbol: text("symbol").notNull(),
  action: text("action").notNull(), // BUY, SELL, HOLD
  quantity: real("quantity").notNull(),
  price: real("price").notNull(),
  timestamp: integer("timestamp", { mode: "timestamp" }).notNull(),
  modelPrediction: real("model_prediction"),
  actualPrice: real("actual_price"),
});

// Portfolio snapshots for tracking performance over time
export const portfolioSnapshots = sqliteTable("portfolio_snapshots", {
  id: integer("id").primaryKey({ autoIncrement: true }),
  timestamp: integer("timestamp", { mode: "timestamp" }).notNull(),
  equity: real("equity").notNull(),
  capital: real("capital").notNull(),
  positions: integer("positions").notNull(),
  dailyReturn: real("daily_return"),
  currentPrice: real("current_price"),
});

// Model performance metrics
export const modelMetrics = sqliteTable("model_metrics", {
  id: integer("id").primaryKey({ autoIncrement: true }),
  modelName: text("model_name").notNull(),
  metric: text("metric").notNull(), // sharpe_ratio, max_drawdown, win_rate, etc.
  value: real("value").notNull(),
  calculatedAt: integer("calculated_at", { mode: "timestamp" }).$defaultFn(() => new Date()),
});

export type UserSettings = typeof userSettings.$inferSelect;
export type Trade = typeof trades.$inferSelect;
export type PortfolioSnapshot = typeof portfolioSnapshots.$inferSelect;
export type ModelMetrics = typeof modelMetrics.$inferSelect;
