"""Make clean, local copies of the two supplied Colab notebooks."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "source": source.splitlines(keepends=True),
        "execution_count": None,
        "outputs": [],
    }


def clean(source: Path, target: Path, kind: str) -> None:
    notebook = json.loads(source.read_text(encoding="utf-8"))
    if kind == "xgboost":
        cells = notebook["cells"][7:29]
        cells.insert(0, code(
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "DATA_DIR = Path('../data/raw')\n"
            "master_stock = pd.read_csv(DATA_DIR / 'master_stock_data.csv', low_memory=False)\n"
            "macro_data = pd.read_csv(DATA_DIR / 'stock_data.csv', low_memory=False)\n"
        ))
    else:
        cells = notebook["cells"][2:17]
        cells.insert(0, code(
            "from pathlib import Path\n"
            "DATA_DIR = Path('../data/raw')\n"
            "OUTPUT_DIR = Path('../results')\n"
            "OUTPUT_DIR.mkdir(parents=True, exist_ok=True)\n"
        ))
        cells[2] = code(
            "master_stock = pd.read_csv(DATA_DIR / 'master_stock_data.csv', low_memory=False)\n"
            "stock = pd.read_csv(DATA_DIR / 'stock_data.csv', low_memory=False)\n"
            "print('Master stock shape:', master_stock.shape)\n"
            "print('Macro shape:', stock.shape)\n"
        )
    for cell in cells:
        cell["metadata"] = {}
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
            cell["source"] = [
                line.replace('task_type="GPU"', 'task_type="CPU"')
                    .replace('    devices="0",\n', '')
                    .replace('"/content/catboost_stock_model.cbm"',
                             'str(OUTPUT_DIR / "catboost_stock_model.cbm")')
                for line in cell["source"]
            ]
    notebook["cells"] = cells
    notebook["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
    target.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    clean(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
