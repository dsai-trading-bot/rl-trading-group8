import { NextResponse } from "next/server";
import { desc, lt } from "drizzle-orm";
import { db } from "@/lib/db";
import { portfolioSnapshots, trades } from "@/lib/db/schema";

const DEFAULT_SYMBOL = process.env.LIVE_SYMBOL ?? "NVDA";

export const runtime = "nodejs";

/**
 * Normalizes various input types into a valid `Date` object or returns `null`
 * if the input cannot be converted into a valid date.
 *
 * Acceptable input types:
 * - `Date`: Returns the input `Date` object if valid, otherwise `null`.
 * - `bigint`: Interpreted as a timestamp (in milliseconds), converted to a `Date`.
 * - `number`: Interpreted as a timestamp (in milliseconds), converted to a `Date`.
 * - `string`: Interpreted as an ISO 8601 timestamp. Trims whitespace, ensures proper
 *   formatting (e.g., replacing the first space with "T", normalizing fractional seconds
 *   to 3 digits, and appending "Z" if necessary). Converts to a `Date` if valid.
 *
 * @param {unknown} value - The input value to be normalized into a `Date`.
 * @returns {Date|null} A `Date` object if the input is successfully normalized
 * or `null` if the input is not a valid date or if the input type is unsupported.
 */
const normalizeTimestamp = (value: unknown): Date | null => {
  if (value instanceof Date) {
    return Number.isNaN(value.getTime()) ? null : value;
  }

  if (typeof value === "bigint") {
    const date = new Date(Number(value));
    return Number.isNaN(date.getTime()) ? null : date;
  }

  if (typeof value === "number") {
    const date = new Date(value);
    return Number.isNaN(date.getTime()) ? null : date;
  }

  if (typeof value === "string") {
    let normalized = value.trim();

    if (normalized.includes(" ")) {
      normalized = normalized.replace(" ", "T");
    }

    const fractionalMatch = normalized.match(/\.\d+/);
    if (fractionalMatch) {
      const fractional = fractionalMatch[0].slice(1, 4);
      normalized = normalized.replace(/\.\d+/, fractional ? `.${fractional}` : "");
    }

    if (!normalized.endsWith("Z") && !/[+-]\d{2}:?\d{2}$/.test(normalized)) {
      normalized = `${normalized}Z`;
    }

    const date = new Date(normalized);
    return Number.isNaN(date.getTime()) ? null : date;
  }

  return null;
};

/**
 * Fetches the latest price for the specified stock symbol from the Alpaca API.
 *
 * @param {string} symbol - The stock symbol for which to retrieve the latest price.
 * @return {Promise<number | null>} A promise that resolves to the latest price as a number if successful, or null if an error occurs or the price cannot be determined.
 */
async function fetchLatestPrice(symbol: string): Promise<number | null> {
  const key = process.env.APCA_API_KEY_ID;
  const secret = process.env.APCA_API_SECRET_KEY;
  if (!key || !secret) {
    return null;
  }

  const url = `https://data.alpaca.markets/v2/stocks/${symbol}/trades/latest?feed=iex`;
  try {
    const response = await fetch(url, {
      headers: {
        "APCA-API-KEY-ID": key,
        "APCA-API-SECRET-KEY": secret,
      },
      cache: "no-store",
    });

    if (!response.ok) {
      return null;
    }

    const data = await response.json();
    const price = Number(data?.trade?.p);
    return Number.isFinite(price) ? price : null;
  } catch {
    return null;
  }
}

export async function GET() {
  const symbol = DEFAULT_SYMBOL;

  const latestSnapshot = await db
    .select()
    .from(portfolioSnapshots)
    .orderBy(desc(portfolioSnapshots.timestamp))
    .limit(1);

  const latest = latestSnapshot[0];

  const historyRows = await db
    .select()
    .from(portfolioSnapshots)
    .orderBy(desc(portfolioSnapshots.timestamp))
    .limit(60);

  const normalizedHistory = historyRows
    .map((row) => ({
      ...row,
      parsedDate: normalizeTimestamp(row.timestamp),
    }))
    .filter((row) => row.parsedDate !== null);

  const equityHistory = normalizedHistory
    .slice()
    .reverse()
    .map((row) => ({
      date: row.parsedDate!.toISOString().slice(0, 10),
      equity: row.equity,
    }));

  const firstSnapshot = historyRows[historyRows.length - 1];

  const startOfDay = new Date();
  startOfDay.setUTCHours(0, 0, 0, 0);

  const prev = normalizedHistory.find(
    (row) => row.parsedDate && row.parsedDate < startOfDay,
  );

  const latestEquity = latest?.equity ?? 0;
  const prevEquity = prev?.equity ?? latestEquity;
  const firstEquity = firstSnapshot?.equity ?? latestEquity;

  const dailyPnL = latestEquity - prevEquity;
  const dailyPnLPercent = prevEquity ? (dailyPnL / prevEquity) * 100 : 0;
  const totalPnL = latestEquity - firstEquity;
  const totalPnLPercent = firstEquity ? (totalPnL / firstEquity) * 100 : 0;

  const priceFromDb = latest?.currentPrice ?? null;
  const livePrice = (await fetchLatestPrice(symbol)) ?? priceFromDb ?? 0;

  const recentTradesRows = await db
    .select()
    .from(trades)
    .orderBy(desc(trades.timestamp))
    .limit(20);

  const recentTrades = recentTradesRows
    .map((trade) => ({
      parsedDate: normalizeTimestamp(trade.timestamp),
      action: trade.action,
      price: trade.price,
      prediction: trade.modelPrediction ?? trade.price,
      quantity: trade.quantity,
    }))
    .filter((trade) => trade.parsedDate !== null)
    .map((trade) => ({
      date: trade.parsedDate!.toISOString().slice(0, 10),
      action: trade.action,
      price: trade.price,
      prediction: trade.prediction,
      quantity: trade.quantity,
    }));

  const predictions = recentTradesRows
    .filter((trade) => trade.modelPrediction !== null || trade.actualPrice !== null)
    .map((trade) => ({
      parsedDate: normalizeTimestamp(trade.timestamp),
      predicted: trade.modelPrediction ?? trade.price,
      actual: trade.actualPrice ?? null,
    }))
    .filter((trade) => trade.parsedDate !== null)
    .slice(0, 10)
    .map((trade) => ({
      date: trade.parsedDate!.toISOString().slice(0, 10),
      predicted: trade.predicted,
      actual: trade.actual,
    }))
    .reverse();

  return NextResponse.json({
    portfolio: {
      symbol,
      equity: latestEquity,
      capital: latest?.capital ?? 0,
      positions: latest?.positions ?? 0,
      currentPrice: livePrice,
      dailyPnL,
      dailyPnLPercent,
      totalPnL,
      totalPnLPercent,
    },
    recentTrades,
    equityHistory,
    predictions,
  });
}
