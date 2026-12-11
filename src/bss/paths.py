"""Portable dataset paths.

Configs and the dataset CSVs (cache_8k indexes, official LibriMix metadata)
contain absolute paths of the machine they were made on (e.g. D:\\Datasets\\...).
On another machine set

    BSS_DATA_ROOT=/workspace/data          # where the datasets live now
    BSS_DATA_ORIG=D:/Datasets              # prefix to replace (this is the default)

and every path starting with BSS_DATA_ORIG (case-insensitive, either slash
style) is rewritten to BSS_DATA_ROOT. Without BSS_DATA_ROOT paths are untouched.
"""

from __future__ import annotations

import os


def resolve(path: str) -> str:
    root = os.environ.get("BSS_DATA_ROOT")
    if not root or not path:
        return path
    orig = os.environ.get("BSS_DATA_ORIG", "D:/Datasets").replace("\\", "/").rstrip("/")
    norm = path.replace("\\", "/")
    if norm.lower().startswith(orig.lower() + "/") or norm.lower() == orig.lower():
        return root.rstrip("/") + norm[len(orig):]
    return path
