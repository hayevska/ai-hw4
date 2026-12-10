"""Generate thin Kaggle notebooks into ``notebooks/``.

Every notebook clones the public repo, finds the competition data, reads the
``HF_TOKEN`` Kaggle secret, installs its own extra packages and runs scripts
from ``src/hw4``.  Results go to ``/kaggle/working``.

Usage: python scripts/build_notebooks.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

NOTEBOOK_DIR = Path(__file__).resolve().parents[1] / "notebooks"
REPO_URL = "https://github.com/hayevska/ai-hw4.git"

KAGGLE_SETTINGS = (
    "**Kaggle settings:** Accelerator *GPU T4 x2*, Internet *on*, "
    "add the competition data (*ukrainian-school-math-slm-hw4-ucu-ai-2026*), "
    "attach the secret `HF_TOKEN` (Add-ons → Secrets)."
)

SETUP_CELL = f'''import glob, os, subprocess, sys

REPO_URL = "{REPO_URL}"
REPO_DIR = "/tmp/ai-hw4"
OUT_DIR = "/kaggle/working"

if not os.path.isdir(REPO_DIR):
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, REPO_DIR], check=True)
os.chdir(REPO_DIR)
os.environ["PYTHONPATH"] = f"{{REPO_DIR}}/src"
sys.path.insert(0, f"{{REPO_DIR}}/src")

train_files = glob.glob("/kaggle/input/**/train.csv", recursive=True)
assert train_files, "competition data is not attached"
os.environ["HW4_DATA_DIR"] = os.path.dirname(train_files[0])
os.environ["TQDM_DISABLE"] = "1"
print("data:", os.environ["HW4_DATA_DIR"])
print("repo:", subprocess.run(["git", "log", "-1", "--oneline"], capture_output=True, text=True).stdout)'''

SECRETS_CELL = '''try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("HF_TOKEN loaded")
except Exception as exc:
    print("HF_TOKEN not available:", type(exc).__name__)'''


@dataclass
class NotebookSpec:
    name: str
    title: str
    description: str
    install: list[str] = field(default_factory=list)
    run: list[str] = field(default_factory=list)


NOTEBOOKS = [
    NotebookSpec(
        name="00_env_check",
        title="00 Environment check",
        description="Checks GPU, preinstalled torch/transformers/vllm versions and runs the CPU unit tests.",
        run=[
            "!nvidia-smi --query-gpu=name,memory.total --format=csv",
            "!python -c \"import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, "
            "'gpus', torch.cuda.device_count())\"",
            "!pip list 2>/dev/null | grep -iE '^(torch|transformers|vllm|peft|trl|unsloth|accelerate|bitsandbytes) '",
            "!python -m pytest -q -p no:cacheprovider 2>&1 | tail -5",
        ],
    ),
]


def build(spec: NotebookSpec) -> nbformat.NotebookNode:
    cells = [
        new_markdown_cell(f"# {spec.title}\n\n{spec.description}\n\n{KAGGLE_SETTINGS}"),
        new_code_cell(SETUP_CELL),
        new_code_cell(SECRETS_CELL),
    ]
    if spec.install:
        cells.append(new_code_cell("\n".join(spec.install)))
    cells.extend(new_code_cell(command) for command in spec.run)
    cells.append(new_code_cell('!ls -la "$OUT_DIR" | head -30'))
    notebook = new_notebook(cells=cells)
    notebook.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return notebook


def main() -> None:
    NOTEBOOK_DIR.mkdir(exist_ok=True)
    for spec in NOTEBOOKS:
        path = NOTEBOOK_DIR / f"{spec.name}.ipynb"
        nbformat.write(build(spec), path)
        print(f"wrote {path.relative_to(NOTEBOOK_DIR.parent)}")


if __name__ == "__main__":
    main()
