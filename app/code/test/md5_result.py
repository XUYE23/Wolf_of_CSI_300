"""Print the md5 checksum for a result file."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path


def md5_file(path: str | Path) -> str:
    data = Path(path).read_bytes()
    return hashlib.md5(data).hexdigest()


if __name__ == "__main__":
    print(md5_file(sys.argv[1]))
