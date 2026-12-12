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

SETUP_CELL = f'''import os, shutil, subprocess, sys

REPO_URL = "{REPO_URL}"
REPO_DIR = "/tmp/ai-hw4"
OUT_DIR = "/kaggle/working"

shutil.rmtree(REPO_DIR, ignore_errors=True)  # always a fresh clone of the latest push
subprocess.run(["git", "clone", "--depth", "1", REPO_URL, REPO_DIR], check=True)
os.chdir(REPO_DIR)
os.environ["PYTHONPATH"] = f"{{REPO_DIR}}/src"
sys.path.insert(0, f"{{REPO_DIR}}/src")

from hw4.data import resolve_data_dir  # finds the competition folder under /kaggle/input

os.environ.pop("HW4_DATA_DIR", None)  # drop a stale value from an earlier run in this session
os.environ["HW4_DATA_DIR"] = str(resolve_data_dir())
os.environ["TQDM_DISABLE"] = "1"
print("data:", os.environ["HW4_DATA_DIR"])
print("python:", sys.version.split()[0], sys.executable)
print("repo:", subprocess.run(["git", "log", "-1", "--oneline"], capture_output=True, text=True).stdout)'''

SECRETS_CELL = '''try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("HF_TOKEN loaded")
except Exception as exc:
    print("HF_TOKEN not available:", type(exc).__name__)'''


PIPELINE_CONFIG_CELL = """SMOKE = "{smoke}"  # "1": small run of every stage; "0": full run
STAGES = "{stages}"  # e.g. "s4,s5" to run only these stages (they always rerun); "" = all
RESUME_DIR = "{resume}"  # earlier run output added as input (searched up to 3 folders deep); "" = none
ROUND2_FORCE_TEST = "{force}"  # "1": r5 runs C on test even if r4 rejected it (marked as a rejected candidate)
os.environ.update(SMOKE=SMOKE, HW4_OUT_DIR=OUT_DIR, HW4_BUDGET_HOURS="{hours}", HW4_STAGES=STAGES,
                  HW4_RESUME_DIR=RESUME_DIR, HW4_ROUND2_FORCE_TEST=ROUND2_FORCE_TEST)
gpu_list = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
os.environ["HW4_GPUS"] = str(max(1, gpu_list.count("GPU ")))
print("SMOKE", SMOKE, "| stages", STAGES or "all", "| budget h", os.environ["HW4_BUDGET_HOURS"],
      "| gpus", os.environ["HW4_GPUS"], "| resume", RESUME_DIR or "-")"""

ROUND2_SUMMARY_CELL = """for name in ("r1_teacher", "r2_rational", "r3_sft_c", "r4_eval_c", "r5_round2"):
    record = summary["stages"].get(name, {})
    print(name, record.get("status"), record.get("minutes"), record.get("error", ""))
report = f"{OUT_DIR}/r4_eval_c/round2_report.json"
if os.path.exists(report):
    decision = json.load(open(report))
    print("accepted:", decision["accepted"], decision["checks"])
    for key in ("val", "weak_val", "synthetic_holdout"):
        part = decision.get(key) or {}
        print(key, "A", (part.get("A") or {}).get("accuracy"), "C", (part.get("C") or {}).get("accuracy"),
              part.get("paired"))
print("submission_round2.csv:", os.path.exists(f"{OUT_DIR}/submission_round2.csv"),
      summary["stages"].get("r5_round2", {}).get("info", {}).get("status"))"""

ROUND2_STAGES = "s0,r1,r2,r3,r4,r5"

SUMMARY_CELL = """import json

summary_path = f"{OUT_DIR}/results/summary.json"
if not os.path.exists(summary_path):
    raise SystemExit(f"no {summary_path}: see {OUT_DIR}/pipeline.log and {OUT_DIR}/logs/")
summary = json.load(open(summary_path))
for name, acc in sorted(summary["val_accuracy"].items(), key=lambda kv: -kv[1])[:25]:
    print(f"{acc:.4f}  {name}")
print("chosen:", json.dumps(summary["chosen"], ensure_ascii=False)[:600])
print("failures:", summary["failures"])
for stage, record in summary["stages"].items():
    print(stage, record.get("status"), record.get("minutes"))"""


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
            "!{sys.executable} -c \"import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, "
            "'gpus', torch.cuda.device_count())\"",
            "!pip list 2>/dev/null | grep -iE '^(torch|transformers|vllm|peft|trl|unsloth|accelerate|bitsandbytes) '",
            "!{sys.executable} -m pytest -q -p no:cacheprovider 2>&1 | tail -5",
        ],
    ),
    *(
        NotebookSpec(
            name=name,
            title=title,
            description=description,
            run=[PIPELINE_CONFIG_CELL.format(smoke=smoke, hours=hours, stages="", resume="", force="0"),
                 "!{sys.executable} -m hw4.pipeline", SUMMARY_CELL],
        )
        for name, title, smoke, hours, description in (
            ("10_pipeline_smoke", "10 Pipeline - SMOKE run", "1", "1",
             "Every stage S0..S7 on tiny subsets (20 val / 30 train / 20 test rows, k=2, 4 SFT steps). "
             "Target: under 30 minutes. Use *Save Version -> Save & Run All (Commit)*."),
            ("10_overnight_pipeline", "10 Overnight pipeline", "0", "10",
             "Full run of stages S0..S7 with a 10 h budget and per-stage time caps. "
             "Use *Save Version -> Save & Run All (Commit)*; outputs land in /kaggle/working."),
        )
    ),
    *(
        NotebookSpec(
            name=name,
            title=title,
            description=description,
            run=[PIPELINE_CONFIG_CELL.format(smoke=smoke, hours=hours, stages=stages, resume="/kaggle/input",
                                             force=force),
                 "!{sys.executable} -m hw4.pipeline", SUMMARY_CELL, ROUND2_SUMMARY_CELL],
        )
        for name, title, smoke, hours, stages, force, description in (
            ("20_round2_smoke", "20 Round 2 - SMOKE check", "1", "1", ROUND2_STAGES, "0",
             ("Round-2 stages on tiny subsets, continuing from the full round-1 output (Add Input -> Notebook "
              "Output of *10 Overnight pipeline*). Target: about 15-20 minutes.")),
            ("20_round2", "20 Round 2 - full run", "0", "4", ROUND2_STAGES, "0",
             ("Round 2 (targeted data for N-ROUND, D-MUL10, F-MIXED; run C; fixed acceptance rule) on top of the "
              "full round-1 output (Add Input -> Notebook Output of *10 Overnight pipeline*). About 2-2.5 h. "
              "Writes submission_round2.csv only if C passes the rule; submission_single.csv is not touched.")),
            ("21_round2_test_candidate", "21 Round 2 - C on test (candidate)", "0", "1", "r5", "1",
             ("Only stage r5: run C greedy on test even though r4 rejected it, writing submission_round2.csv; "
              "the r5 manifest marks it 'candidate, rejected by rule: ...'. Add Input -> Notebook Output of "
              "*20 Round 2 - full run* (the only input besides the competition). About 15 min. "
              "submission_single.csv is not touched.")),
        )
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
    for index, cell in enumerate(cells):
        cell.id = f"{spec.name}-{index}"  # stable ids: rebuilding does not change unchanged notebooks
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
