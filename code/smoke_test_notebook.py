"""
Runs every code cell of notebooks/04_banglabert_colab.ipynb on a tiny CPU subset
(64 training articles, 1 epoch, max length 64) to catch errors before using Colab GPU time.

Usage: .venv/Scripts/python code/smoke_test_notebook.py <empty_work_dir>
"""
import json
import os
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
work = Path(sys.argv[1]).resolve()
(work / "data").mkdir(parents=True, exist_ok=True)
for f in ["train.csv.gz", "val.csv.gz", "test.csv.gz", "baseline_results.csv"]:
    shutil.copy(ROOT / "data" / "colab" / f, work / "data" / f)

os.environ["SMOKE_TEST"] = "1"
os.environ["BANGLAFAKE_BASE"] = str(work)
nb = json.loads((ROOT / "notebooks" / "04_banglabert_colab.ipynb").read_text(encoding="utf-8"))
ns = {"__name__": "__main__"}
for i, cell in enumerate(c for c in nb["cells"] if c["cell_type"] == "code"):
    src = "".join(cell["source"])
    src = "\n".join(l for l in src.split("\n") if not l.lstrip().startswith(("!", "%")))
    print(f"\n===== code cell {i + 1} =====")
    exec(compile(src, f"cell{i + 1}", "exec"), ns)
print("\nSMOKE TEST PASSED")
