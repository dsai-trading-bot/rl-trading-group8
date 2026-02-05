from datetime import datetime
from typing import Optional

# SQLAlchemy 2.0 Imports
import os
from pathlib import Path
from sqlalchemy import create_engine, String, Float, Integer, select, DateTime
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "trading_bot.db"
DB_PATH = Path(os.getenv("TRADING_BOT_DB_PATH", str(DEFAULT_DB_PATH)))
DB_PATH.parent.mkdir(parents=True, exist_ok=True)
DATABASE_URL = f"sqlite:///{DB_PATH}"
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)


class Base(DeclarativeBase):
    pass


class Trade(Base):
    """Logs every trade your bot executes."""
    __tablename__ = "trades"

    id: Mapped[int] = mapped_column(primary_key=True)
    symbol: Mapped[str] = mapped_column(String(20))
    action: Mapped[str] = mapped_column(String(10))  # BUY / SELL
    quantity: Mapped[float] = mapped_column(Float)
    price: Mapped[float] = mapped_column(Float)
    timestamp: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    model_prediction: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    actual_price: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    def __repr__(self):
        return f"<Trade(symbol={self.symbol}, action={self.action}, price={self.price})>"


class PortfolioSnapshot(Base):
    """Stores portfolio snapshots for the live dashboard."""
    __tablename__ = "portfolio_snapshots"

    id: Mapped[int] = mapped_column(primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, index=True)
    equity: Mapped[float] = mapped_column(Float)
    capital: Mapped[float] = mapped_column(Float)
    positions: Mapped[int] = mapped_column(Integer)
    daily_return: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    current_price: Mapped[Optional[float]] = mapped_column(Float, nullable=True)


Base.metadata.create_all(engine)

def log_trade(
    symbol: str,
    action: str,
    price: float,
    quantity: float,
    model_prediction: Optional[float] = None,
    actual_price: Optional[float] = None,
):
    """
    Saves a trade to the database.
    Usage: log_trade('NVDA', 'BUY', 95000.50, 0.01)
    """
    with SessionLocal() as session:
        new_trade = Trade(
            symbol=symbol,
            action=action,
            price=price,
            quantity=quantity,
            timestamp=datetime.utcnow(),
            model_prediction=model_prediction,
            actual_price=actual_price,
        )
        session.add(new_trade)
        session.commit()
        print(f" Trade Logged: {action.upper()} {symbol} @ {price}")


def log_portfolio_snapshot(
    equity: float,
    capital: float,
    positions: int,
    current_price: Optional[float] = None,
    daily_return: Optional[float] = None,
):
    """Logs a portfolio snapshot for the live dashboard."""
    with SessionLocal() as session:
        snapshot = PortfolioSnapshot(
            equity=equity,
            capital=capital,
            positions=positions,
            daily_return=daily_return,
            current_price=current_price,
            timestamp=datetime.utcnow(),
        )
        session.add(snapshot)
        session.commit()


def get_latest_snapshot() -> Optional[PortfolioSnapshot]:
    with SessionLocal() as session:
        return session.execute(
            select(PortfolioSnapshot).order_by(PortfolioSnapshot.timestamp.desc())
        ).scalar()


def get_recent_trades(limit: int = 20):
    with SessionLocal() as session:
        return session.execute(
            select(Trade).order_by(Trade.timestamp.desc()).limit(limit)
        ).scalars().all()


# --- Example Usage (Run this once to test) ---
if __name__ == "__main__":
    log_trade("NVDA", "BUY", 950.00, 0.5, model_prediction=960.0, actual_price=950.0)
    log_portfolio_snapshot(equity=10000.0, capital=7000.0, positions=1, current_price=950.0)
    latest = get_latest_snapshot()
    print(f"Latest snapshot: {latest}")