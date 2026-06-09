import logging
import datetime
import os
import sys

# Global cache so all scripts share one run directory
_GLOBAL_RUN_DIR = None

def init_run_logger(name: str, level=logging.INFO):
    """
    Initialize a logger for a single script inside a shared run folder.

    Example usage:
        logger, RUN_DIR = init_run_logger("collect")
        logger.info("Hello")

    Returns:
        logger: configured logger object
        RUN_DIR: the folder for this run (logs/run_<ts>/)
    """
    global _GLOBAL_RUN_DIR

    # If the run folder has not been created, create one
    if _GLOBAL_RUN_DIR is None:
        ts = os.environ.get("RUN_TS")
        if ts is None:
            ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

        run_dir = os.path.join("logs", f"run_{ts}")
        os.makedirs(run_dir, exist_ok=True)
        _GLOBAL_RUN_DIR = run_dir
    else:
        run_dir = _GLOBAL_RUN_DIR

    # Log file for THIS script
    log_file = os.path.join(run_dir, f"{name}.log")

    # Configure logging handlers only once
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    # Avoid adding duplicate handlers if the script imports multiple modules
    if not logger.handlers:
        file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        stream_handler = logging.StreamHandler(sys.stdout)

        formatter = logging.Formatter(
            "[%(asctime)s] %(levelname)s %(name)s - %(message)s"
        )
        file_handler.setFormatter(formatter)
        stream_handler.setFormatter(formatter)

        logger.addHandler(file_handler)
        logger.addHandler(stream_handler)

    logger.info("==== Logger initialized for '%s' (run folder: %s) ====",
                name, run_dir)

    return logger, run_dir
