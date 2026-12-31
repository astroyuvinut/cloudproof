import os
from pathlib import Path


def data_dir() -> Path:
    return Path(os.environ.get("CLOUDPROOF_DATA", Path.home() / "cloudproof-data"))
