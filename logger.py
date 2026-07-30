"""
utils/logger.py
----------------
Centralized logger factory. Every module gets a consistently-formatted
logger that writes to both console and a rotating log file under logs/.
"""

import logging
import sys
from logging.handlers import RotatingFileHandler

from config import LOGS_DIR

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_configured_loggers = {}


def get_logger(name: str) -> logging.Logger:
    """
    Return a configured logger instance for the given module name.
    Safe to call multiple times - handlers are only attached once per name.
    """
    if name in _configured_loggers:
        return _configured_loggers[name]

    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # Rotating file handler (5 MB x 3 backups)
    file_handler = RotatingFileHandler(
        LOGS_DIR / "pcb_inspection.log", maxBytes=5 * 1024 * 1024, backupCount=3
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    _configured_loggers[name] = logger
    return logger
