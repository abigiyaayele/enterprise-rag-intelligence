import logging


def configure_logging(level: str) -> None:
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    # These libraries log every request or file check at INFO.
    for noisy in ("httpx", "httpx2", "sentence_transformers", "pypdf"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
