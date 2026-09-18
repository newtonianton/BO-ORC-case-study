from __future__ import annotations

import logging
import os
import warnings
from typing import Optional

_DEFAULT_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
_DATE_FORMAT = "%H:%M:%S"

ROOT_LOGGER_NAME = "orc_bo"


def configure_logging(level: Optional[str | int] = None, *, force: bool = False) -> logging.Logger:
    if level is None:
        level = os.environ.get("ORC_BO_LOGLEVEL", "INFO")
    if isinstance(level, str):
        level = level.upper()

    logger = logging.getLogger(ROOT_LOGGER_NAME)
    logger.setLevel(level)

    if force:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)

    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_DEFAULT_FORMAT, datefmt=_DATE_FORMAT))
        logger.addHandler(handler)

    logger.propagate = False
    return logger


def get_logger(name: str) -> logging.Logger:
    if not name.startswith(ROOT_LOGGER_NAME):
        name = f"{ROOT_LOGGER_NAME}.{name}"
    return logging.getLogger(name)


def configure_warnings(show: bool = False) -> None:
    if show:
        return
    try:
        from botorch.exceptions.warnings import OptimizationWarning

        warnings.filterwarnings("ignore", category=OptimizationWarning)
    except Exception:
        pass
    try:
        from linear_operator.utils.warnings import NumericalWarning

        warnings.filterwarnings("ignore", category=NumericalWarning)
    except Exception:
        pass
