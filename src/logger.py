"""Logging to the console and to a timestamped file in logs/."""
import logging
import sys
from datetime import datetime
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
FORMAT = "[%(asctime)s] %(name)s:%(lineno)d %(levelname)s %(message)s"


def setup_logging() -> Path:
    """Configure logging for a command-line run and return the log file's path."""
    LOG_DIR.mkdir(exist_ok=True)
    log_file = LOG_DIR / f"{datetime.now():%Y-%m-%d_%H-%M-%S}.log"
    logging.basicConfig(
        level=logging.INFO,
        format=FORMAT,
        handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stderr)],
    )
    return log_file
