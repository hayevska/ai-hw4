import json
import time

from hw4 import pipeline
from hw4.config import SMOKE
from hw4.pipeline import Ctx, StageSpec, choose_base, expand_strategies, pick_best, run_stage


def _ctx(tmp_path, minutes_left: float = 600) -> Ctx:
    return Ctx(root=tmp_path, sizes=SMOKE, smoke=True, deadline=time.monotonic() + minutes_left * 60, gpus=2,
               summary={"stages": {}})


def test_pick_best_ties_and_filter():
    accs = {"mamay__cot": 0.9, "gemma__cot": 0.9, "mamay__sc_cot": 0.95}
    assert pick_best(accs, lambda n: n.endswith("__cot")) == "gemma__cot"
    assert pick_best(accs, lambda n: "sc" in n) == "mamay__sc_cot"
    assert pick_best(accs, lambda n: False) is None


def test_choose_base_uses_val_only():
    accs = {"gemma__pot": 0.88, "mamay__cot": 0.86, "sft_A__sft": 0.99}
    assert choose_base(accs, ["gemma", "mamay"]) == "gemma"
    assert choose_base({}, ["mamay"]) == "mamay"


def test_expand_strategies_adds_sources_once():
    assert expand_strategies(["cot", "cot_pot"]) == ["cot", "pot", "sc_cot", "sc_pot", "cot_pot"]


def test_run_stage_isolates_failures_and_resumes(tmp_path):
    ctx = _ctx(tmp_path)
    calls = []

    def boom(_ctx):
        raise RuntimeError("bad")

    def ok(_ctx):
        calls.append(1)
        return {"x": 1}

    run_stage(ctx, StageSpec("s_fail", boom, (1, 1), (5, 5)), reserve_min=0)
    run_stage(ctx, StageSpec("s_ok", ok, (1, 1), (5, 5)), reserve_min=0)
    run_stage(ctx, StageSpec("s_ok", ok, (1, 1), (5, 5)), reserve_min=0)
    assert json.loads((tmp_path / "s_fail" / "stage_manifest.json").read_text())["status"] == "failed"
    assert calls == [1]
    summary = json.loads((tmp_path / "results" / "summary.json").read_text())
    assert summary["failures"] == {"s_fail": "RuntimeError: bad"}


def test_time_guard_skips_stage(tmp_path):
    ctx = _ctx(tmp_path, minutes_left=10)
    run_stage(ctx, StageSpec("s_long", lambda c: {}, (100, 30), (200, 60)), reserve_min=5)
    assert json.loads((tmp_path / "s_long" / "stage_manifest.json").read_text())["status"] == "skipped_time"


def test_s6_copies_fallback_when_nothing_is_runnable(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path)
    (tmp_path / "submission_fallback.csv").write_text("id,answer\na,1\n")
    monkeypatch.setattr(pipeline, "val_accuracies", lambda _ctx: {})
    info = pipeline.s6_final(ctx)  # copies, does not raise
    assert (tmp_path / "submission_single.csv").read_text() == "id,answer\na,1\n"
    assert (tmp_path / "submission_sc.csv").exists()
    assert info["best_single"] is None
