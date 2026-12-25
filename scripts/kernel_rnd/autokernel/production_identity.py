"""Shared identities for the frozen tree and its versioned consumers.

Discovery verifies its sealed v11 pin against the tree. C3 receipts retain the
v10 measurement pin from production_pins. The loop resolves the live tree's HEAD.
"""
from pathlib import Path
from typing import Mapping

from .production_pins import PRODUCTION_BRANCH, PRODUCTION_COMMIT, PRODUCTION_REPO

__all__ = [
    "BACKEND_BUILD_DIRS", "FROZEN_PRODUCTION_BRANCH", "FROZEN_PRODUCTION_HEAD",
    "FROZEN_PRODUCTION_PATH", "PRODUCTION_BRANCH", "PRODUCTION_COMMIT",
]

FROZEN_PRODUCTION_PATH = Path(PRODUCTION_REPO)
FROZEN_PRODUCTION_BRANCH = "production-consolidated-v11"
FROZEN_PRODUCTION_HEAD = "32a68f07aa52a7ece99bcccd365119071bb7feea"

#: Shipped build subdirectories for the llama.cpp CPU and GPU backends.
BACKEND_BUILD_DIRS: Mapping[str, str] = {
    "llama_cpu": "build",
    "llama_gpu": "build-hip",
}
