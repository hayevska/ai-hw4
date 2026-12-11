import json

import pandas as pd

from hw4 import infer
from hw4.backends import BackendSpec, GenParams, GenStats
from hw4.infer import RunConfig, combine_cot_pot, finalize, generate, majority_vote, pred_path


class StubTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        return "\n".join(m["content"] for m in messages)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) % 256 for c in text[:50]]}


class StubBackend:
    """Fixed outputs: a program printing 1, or a text answer 1 (never looks at the problem)."""

    tokenizer = StubTokenizer()
    template_kwargs: dict = {}
    last_stats = GenStats(seconds=1.0, new_tokens=10)

    def generate(self, prompts, params: GenParams):
        text = "Міркування.\n```python\nprint(1)\n```" if params.max_new_tokens == infer.PROGRAM_TOKENS else "Відповідь: 1"
        return [[text] * params.n for _ in prompts]


def test_majority_vote():
    assert majority_vote(["2", None, "3", "3"]) == "3"
    assert majority_vote(["2", "3"]) == "2"
    assert majority_vote([None, None]) is None


def test_combine_cot_pot_agreement_and_vote():
    cot = pd.DataFrame({"id": ["a", "b"], "prediction": ["1", "2"]})
    pot = pd.DataFrame({"id": ["a", "b"], "prediction": ["1", "5"]})
    sc_pot = pd.DataFrame({"id": ["a", "b"], "samples": [json.dumps(["9"]), json.dumps(["5", "5"])]})
    out = combine_cot_pot({"cot": cot, "pot": pot, "sc_cot": None, "sc_pot": sc_pot})
    assert out["prediction"].tolist() == ["1", "5"]


def test_sharded_generation_merges_and_evaluates(tmp_path, monkeypatch, data_available):
    monkeypatch.setattr(infer, "load_backend", lambda *args, **kwargs: StubBackend())
    names = ["direct", "pot", "cot", "cot_pot"]
    for shard in ((0, 2), (1, 2)):
        generate(RunConfig(model="stub", tag="stub", spec=BackendSpec("hf", "float16"), split="val",
                           names=tuple(names), k=2, limit=10, root=tmp_path, shard=shard))
    assert pred_path(tmp_path, "stub", "pot", "val", (1, 2)).exists()
    assert finalize(tmp_path, "stub", names, "val", limit=10, n_shards=2) == names
    merged = pd.read_csv(pred_path(tmp_path, "stub", "pot", "val"), dtype=str)
    assert len(merged) == 10 and set(merged["prediction"]) == {"1"}
    metrics = json.loads((tmp_path / "results" / "stub__cot_pot_metrics.json").read_text())
    assert metrics["n"] == 10


def test_unsharded_run_writes_metrics(tmp_path, monkeypatch, data_available):
    """Regression: an unsharded val run must leave <tag>__<strategy>_metrics.json (S1 reads it)."""
    monkeypatch.setattr(infer, "load_backend", lambda *args, **kwargs: StubBackend())
    cfg = RunConfig(model="stub", tag="stub", spec=BackendSpec("hf", "float16res"), split="val",
                    names=("cot",), k=1, limit=10, root=tmp_path)
    generate(cfg)
    assert finalize(tmp_path, "stub", ["cot"], "val", limit=10) == ["cot"]
    assert (tmp_path / "results" / "stub__cot_metrics.json").exists()
    stats = json.loads((tmp_path / "results" / "gen_stats.jsonl").read_text().splitlines()[0])
    assert stats["strategy"] == "cot" and stats["rows"] == 10


def test_rows_csv_split_runs_without_evaluation(tmp_path, monkeypatch, data_available):
    monkeypatch.setattr(infer, "load_backend", lambda *args, **kwargs: StubBackend())
    rows = tmp_path / "holdout.csv"
    pd.DataFrame({"id": ["h1", "h2"], "skill": ["N-ROUND"] * 2, "skill_title": ["T"] * 2,
                  "statement": ["Округли число 15 до десятків.", "Округли число 14 до десятків."],
                  "answer": ["20", "10"]}).to_csv(rows, index=False)
    cfg = RunConfig(model="stub", tag="stub", spec=BackendSpec("hf", "float16"), split="synth_eval",
                    names=("direct",), k=1, limit=None, root=tmp_path, rows_csv=rows)
    generate(cfg)
    assert finalize(tmp_path, "stub", ["direct"], "synth_eval", None, rows_csv=rows) == ["direct"]
    assert len(pd.read_csv(pred_path(tmp_path, "stub", "direct", "synth_eval"))) == 2
    assert not list((tmp_path / "results").glob("*_metrics.json"))
