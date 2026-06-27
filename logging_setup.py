import logging
from pathlib import Path


def setup_logging(log_dir: str):

    Path(log_dir).mkdir(
        parents=True,
        exist_ok=True,
    )

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(
                f"{log_dir}/processing.log",
                encoding="utf-8",
            ),
            logging.StreamHandler(),
        ],
    )