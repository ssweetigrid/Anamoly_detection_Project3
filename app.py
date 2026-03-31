"""
Run the project2 anomaly-detection Streamlit app from the **repo root**:

    streamlit run app.py

The real UI lives in ``project2/app.py``.
"""

from pathlib import Path
import runpy

_ROOT = Path(__file__).resolve().parent
_APP = _ROOT / "project2" / "app.py"
if not _APP.is_file():
    raise SystemExit(f"Missing {_APP}. Expected project2/app.py next to this file.")
runpy.run_path(str(_APP), run_name="__main__")
