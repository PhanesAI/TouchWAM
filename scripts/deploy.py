"""Thin launcher for the TouchWAM policy server.

Kept for source-tree workflows (``python scripts/deploy.py``) where the touchwam
package is not pip-installed: injects the repo root + third_party into
``sys.path``, then delegates to the canonical CLI in
``touchwam.serving.server`` — the same code path as the ``touchwam-serve``
console script, with the identical flag set (see ``--help``).
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "third_party"))

from touchwam.serving.server import main  # noqa: E402

if __name__ == "__main__":
    main()
