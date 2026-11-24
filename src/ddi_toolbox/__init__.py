"""Machine-learning tools for drug-drug interaction prediction."""

import os

from dotenv import load_dotenv

load_dotenv()
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TABPFN_DISABLE_TELEMETRY"] = "1"

__version__ = "0.0.0"
