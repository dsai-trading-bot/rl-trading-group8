import argparse
import time
import importlib.util
from pathlib import Path
from typing import Any

# Internal Project Imports
from utils import load_config


def _load_live_trader() -> Any:
    """
    Dynamically loads the live trader module from the project source directory.

    This function resolves the absolute path to 'src/live_trading/live_trader.py' 
    relative to this script's location and imports it using importlib.

    Returns:

    module
        The loaded 'live_trader' module containing trading execution logic.
    """
    # Resolve the root directory (one level up from 'scripts/')
    root = Path(__file__).resolve().parents[1]
    module_path = root / "src" / "live_trading" / "live_trader.py"
    
    # Standard Python dynamic import boilerplate
    spec = importlib.util.spec_from_file_location("live_trader", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    
    return module


def main() -> None:
    """
    Main entry point for executing live trading operations.

    This function parses command-line arguments, loads the environment configuration, 
    and determines whether to run a single trade execution or enter a 
    continuous trading loop.

    Command Line Arguments
    ----------------------
    --config : str
        Path to the configuration file (default: ./scripts/configs/live_config.py).
    --loop : bool
        If flag is present, the script runs indefinitely at specified intervals.
    --interval : int
        Seconds to wait between loop iterations (default: 86,400 / 24 hours).
    --force : bool
        If flag is present, attempts to execute trades regardless of market status.
    """
    # 1. Setup Argument Parsing
    parser = argparse.ArgumentParser(description="Alpaca Live Trading Execution Script")
    parser.add_argument("--config", default="./scripts/configs/live_config.py")
    parser.add_argument("--loop", action="store_true", help="Run continuously (daily interval)")
    parser.add_argument("--interval", type=int, default=86_400, help="Loop interval in seconds")
    parser.add_argument("--force", action="store_true", help="Force a trade even if market is closed")

    args = parser.parse_args()
    
    # 2. Load Configuration and Trading Module
    cfg = load_config(args.config)
    live_trader = _load_live_trader()
    
    # Extract the core execution function
    run_live_once = live_trader.run_live_once

    # 3. Execution Logic
    if args.loop:
        # Continuous Execution Mode
        while True:
            run_live_once(cfg, force_trade=args.force)
            # Wait for the specified interval before the next check
            time.sleep(args.interval)
    else:
        # Single Execution Mode
        run_live_once(cfg, force_trade=args.force)


if __name__ == "__main__":
    main()