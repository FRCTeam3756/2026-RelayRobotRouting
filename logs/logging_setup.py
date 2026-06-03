"""
Copyright (c) FRC Team 3756 RamFerno.
Open Source Software; you can modify and/or share it under the terms of
the license viewable in the root directory of this project.
"""

import os
import io
import sys
import logging
import inspect
from logging import Logger
from datetime import datetime

from constants.logging import LoggingConstants

###############################################################


_LOG_SESSION_DIR = None


def _get_log_session_dir() -> str:
    global _LOG_SESSION_DIR

    if _LOG_SESSION_DIR is None:
        now_ts = int(datetime.now().timestamp())
        bucketed_ts = now_ts - (now_ts % 10)
        bucketed_time = datetime.fromtimestamp(bucketed_ts)
        _LOG_SESSION_DIR = f"logs/files/{bucketed_time:%Y-%m-%d_%H-%M-%S}"

    return _LOG_SESSION_DIR


def _resolve_logger_name() -> str:
    frame = inspect.currentframe()
    caller = frame.f_back.f_back if frame is not None and frame.f_back is not None else None

    if caller is not None:
        owner = caller.f_locals.get("self")
        if owner is not None:
            logger_name = f"{owner.__class__.__module__}.{owner.__class__.__name__}"
            del frame
            return logger_name

        module_name = caller.f_globals.get("__name__", "app")
        del frame
        return module_name.rsplit(".", 1)[-1]

    del frame
    return "app"


def setup_logger() -> Logger:
    logger_name = _resolve_logger_name()
    log_dir = _get_log_session_dir()
    os.makedirs(log_dir, exist_ok=True)
    log_file_path = os.path.join(log_dir, f"{logger_name}.log")

    logger = logging.getLogger(logger_name)
    logger.setLevel(LoggingConstants.LOG_LEVEL)
    logger.propagate = False

    stdout_encoding = getattr(sys.stdout, "encoding", None)
    if stdout_encoding is None or stdout_encoding.lower() != 'utf-8':
        sys.stdout = io.TextIOWrapper(
            sys.stdout.buffer,
            encoding='utf-8',
            errors='replace'
        )

    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    for handler in logger.handlers:
        if isinstance(handler, logging.FileHandler):
            if handler.baseFilename == os.path.abspath(log_file_path):
                return logger
            break

    file_handler = logging.FileHandler(
        log_file_path, mode="a", encoding="utf-8")
    file_handler.setLevel(LoggingConstants.LOG_LEVEL)
    file_handler.setFormatter(formatter)

    logger.addHandler(file_handler)

    return logger
