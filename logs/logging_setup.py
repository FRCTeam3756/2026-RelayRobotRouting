"""
Copyright (c) FRC Team 3756 RamFerno.
Open Source Software; you can modify and/or share it under the terms of
the license viewable in the root directory of this project.
"""

import os
import io
import sys
import logging
from logging import Logger
from datetime import datetime

from constants.logging import LoggingConstants

###############################################################


def setup_logger(file_name: str) -> Logger:
    now_ts = int(datetime.now().timestamp())
    bucketed_ts = now_ts - (now_ts % 10)
    bucketed_time = datetime.fromtimestamp(bucketed_ts)

    log_dir = f"logs/files/{bucketed_time:%Y-%m-%d_%H-%M-%S}"
    os.makedirs(log_dir, exist_ok=True)
    log_file_path = os.path.join(log_dir, f"{file_name}.log")

    logger = logging.getLogger(file_name)
    logger.setLevel(LoggingConstants.LOG_LEVEL)

    if sys.stdout.encoding.lower() != 'utf-8':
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

    file_handler = logging.FileHandler(
        log_file_path, mode="a", encoding="utf-8")
    file_handler.setLevel(LoggingConstants.LOG_LEVEL)
    file_handler.setFormatter(formatter)

    if not logger.hasHandlers():
        logger.addHandler(file_handler)

    return logger