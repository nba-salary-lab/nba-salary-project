"""脚本公共引导：无需预先 pip install -e . 即可直接导入 src/nba_salary。"""

from __future__ import annotations

from pathlib import Path
import sys


def setup_src_path() -> Path:
    project_root = Path(__file__).resolve().parents[1]
    src_dir = project_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    return project_root
