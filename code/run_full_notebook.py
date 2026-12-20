"""
Executes notebooks/BanglaFake_Full_Pipeline.ipynb locally (CPU) and saves it WITH all outputs, so the
results can be viewed without re-running. Part 7 (BanglaBERT training) is skipped without a GPU.

Usage: .venv/Scripts/python code/run_full_notebook.py <work_dir>
"""
import os, shutil, sys
from pathlib import Path
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
work = Path(sys.argv[1]).resolve()
(work / "raw").mkdir(parents=True, exist_ok=True)
for f in (ROOT / "data" / "colab_full").glob("*.csv.gz"):
    if not (work / "raw" / f.name).exists():
        shutil.copy(f, work / "raw" / f.name)
os.environ["BANGLAFAKE_BASE"] = str(work)
nb_path = ROOT / "notebooks" / "BanglaFake_Full_Pipeline.ipynb"
nb = nbformat.read(nb_path, as_version=4)
NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(work)}}).execute()
nbformat.write(nb, nb_path)
print("executed and saved with outputs:", nb_path)
