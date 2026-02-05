import { drizzle } from "drizzle-orm/better-sqlite3";
import Database from "better-sqlite3";
import * as schema from "./schema";
import path from "path";
import fs from "fs";

// Database file stored in the project root data directory (configurable for deployments)
const dbPath =
	process.env.TRADING_BOT_DB_PATH ??
	path.join(process.cwd(), "..", "data", "trading_bot.db");

const dbDir = path.dirname(dbPath);
if (!fs.existsSync(dbDir)) {
	fs.mkdirSync(dbDir, { recursive: true });
}

const sqlite = new Database(dbPath);
export const db = drizzle(sqlite, { schema });

export * from "./schema";
