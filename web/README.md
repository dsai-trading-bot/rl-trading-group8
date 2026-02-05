# Trading Bot Dashboard

Web dashboard for the DSAI Trading Bot university project.

## Tech Stack

- **Framework:** Next.js 16 (App Router)
- **UI:** shadcn/ui + Tailwind CSS v4
- **Charts:** Recharts
- **Database:** SQLite + Drizzle ORM (prepared for future use)
- **Data Source:** CSV files from Python backtesting pipeline

## Getting Started

```bash
# Install dependencies
pnpm install

# Run development server
pnpm dev

# Build for production
pnpm build
```

Open [http://localhost:3000](http://localhost:3000) to view the dashboard.

## Project Structure

```
src/
├── app/                      # Next.js App Router pages
│   ├── page.tsx              # Home/Overview
│   ├── live-performance/     # Live trading dashboard
│   ├── statistical-foundation/ # Model comparison & backtesting
│   └── settings/             # Configuration
├── components/
│   ├── ui/                   # shadcn/ui components
│   ├── charts/               # Custom chart components
│   └── layout/               # Layout components (sidebar, etc.)
└── lib/
    ├── data/                 # Data loading & types
    │   ├── types.ts          # TypeScript interfaces
    │   └── backtest-loader.ts # CSV parsing utilities
    ├── db/                   # Drizzle ORM setup
    │   ├── schema.ts         # Database schema
    │   └── index.ts          # DB connection
    └── utils.ts              # Utility functions
```

## Pages

### Live Performance (/live-performance)
- Portfolio value and P&L tracking
- Recent trades table
- Equity curve chart
- Prediction vs actual price chart

### Statistical Foundation (/statistical-foundation)
- Model comparison bar charts
- Equity curve comparison across models
- Performance metrics radar chart
- Detailed metrics table (Sharpe, drawdown, win rate, etc.)

### Settings (/settings)
- Risk tolerance configuration
- Capital settings
- Connection status

## Data Integration

The dashboard reads backtest results from CSV files located at:
```
../results/time_series/dev/backtesting_results/
```

Each CSV file should follow this format:
```csv
date,y_true,y_pred,action,quantity,portfolio_num_positions,portfolio_equity,portfolio_capital
```

## Live Trading Integration

The /live-performance page now polls a live API endpoint that reads the trading SQLite DB and fetches the current price from Alpaca.

Required environment variables (server-side):

```
APCA_API_KEY_ID=...
APCA_API_SECRET_KEY=...
TRADING_BOT_DB_PATH=/absolute/path/to/data/trading_bot.db
LIVE_SYMBOL=NVDA
```

## Results Path (Backtests & Reports)

By default, the dashboard expects results at:

```
../results/time_series/
```

You can override the base path using:

```
TRADING_BOT_RESULTS_PATH=/absolute/path/to/results/time_series
```

## Database (Future)

SQLite database schema is prepared for:
- User settings
- Trade history
- Portfolio snapshots
- Model metrics

To set up the database:
```bash
pnpm db:generate  # Generate migrations
pnpm db:migrate   # Run migrations
pnpm db:studio    # Open Drizzle Studio
```
