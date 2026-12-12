import json
import time

import pandas as pd
import pytest

from hw4 import pipeline
from hw4.config import SMOKE
from hw4.data import resolve_data_dir
from hw4.pipeline import (
    Ctx,
    StageSpec,
    choose_base,
    estimate_test_minutes,
    expand_strategies,
    parse_stages,
    pick_best,
    run_stage,
    single_candidates,
    val_accuracies,
)


def _ctx(tmp_path, minutes_left: float = 600, selected=None) -> Ctx:
    return Ctx(root=tmp_path, sizes=SMOKE, smoke=True, deadline=time.monotonic() + minutes_left * 60, gpus=2,
               selected=selected, summary={"stages": {}})


def _spec(name, fn, est=1, cap=5, reserve=0):
    return StageSpec(name, fn, (est, est), (cap, cap), (reserve, reserve))


def _metrics(root, name, acc, n=20):
    (root / "results").mkdir(parents=True, exist_ok=True)
    (root / "results" / f"{name}_metrics.json").write_text(json.dumps({"name": name, "n": n, "accuracy": acc}))


def test_pick_best_ties_and_filter():
    accs = {"mamay__cot": 0.9, "gemma__cot": 0.9, "mamay__sc_cot": 0.95}
    assert pick_best(accs, lambda n: n.endswith("__cot")) == "gemma__cot"
    assert pick_best(accs, lambda n: "sc" in n) == "mamay__sc_cot"
    assert pick_best(accs, lambda n: False) is None


def test_choose_base_uses_val_only():
    accs = {"gemma__pot": 0.88, "mamay__cot": 0.86, "sft_A__sft": 0.99}
    assert choose_base(accs, ["gemma", "mamay"]) == "gemma"
    assert choose_base({}, ["gemma", "mamay"]) == "mamay"


def test_val_accuracies_ignores_partial_runs(tmp_path):
    _metrics(tmp_path, "mamay__cot", 0.8)
    _metrics(tmp_path, "gemma__cot", 0.9, n=7)
    assert val_accuracies(_ctx(tmp_path)) == {"mamay__cot": 0.8}


def test_expand_strategies_adds_sources_once():
    assert expand_strategies(["cot", "cot_pot"]) == ["cot", "pot", "sc_cot", "sc_pot", "cot_pot"]


def test_single_candidates_chain_ends_with_default():
    accs = {"sft_A__sc_sft": 0.97, "sft_A__sft": 0.95, "mamay__cot": 0.85, "gemma__cot_pot": 0.9}
    chain = single_candidates(accs, lambda n: True, "mamay__cot")
    # single-pass first (sft_A__sft, mamay__cot), then others; top 3 kept; default moved to the end
    assert chain == ["sft_A__sft", "sft_A__sc_sft", "mamay__cot"]
    assert single_candidates({}, lambda n: True, "mamay__cot") == ["mamay__cot"]


def test_parse_stages():
    assert parse_stages("") is None
    assert parse_stages("s4, S5") == {"s4", "s5"}
    with pytest.raises(ValueError):
        parse_stages("s9")


def test_run_stage_isolates_failures_and_resumes(tmp_path):
    ctx = _ctx(tmp_path)
    calls = []

    def boom(_ctx):
        raise pipeline.StageError("bad", {"detail": 1})

    def ok(_ctx):
        calls.append(1)
        return {"x": 1}

    run_stage(ctx, _spec("s1_fail", boom))
    run_stage(ctx, _spec("s2_ok", ok))
    run_stage(ctx, _spec("s2_ok", ok))
    manifest = json.loads((tmp_path / "s1_fail" / "stage_manifest.json").read_text())
    assert manifest["status"] == "failed" and manifest["info"] == {"detail": 1}
    assert calls == [1]
    summary = json.loads((tmp_path / "results" / "summary.json").read_text())
    assert summary["failures"] == {"s1_fail": "StageError: bad"}


def test_selected_stages_rerun_and_others_are_skipped(tmp_path):
    calls = []
    first = _ctx(tmp_path)
    run_stage(first, _spec("s4_x", lambda c: calls.append("s4") or {}))
    selected = _ctx(tmp_path, selected={"s4"})
    run_stage(selected, _spec("s4_x", lambda c: calls.append("s4") or {}))
    run_stage(selected, _spec("s5_y", lambda c: calls.append("s5") or {}))
    assert calls == ["s4", "s4"]
    assert not (tmp_path / "s5_y").exists()


def test_time_guard_skips_stage(tmp_path):
    ctx = _ctx(tmp_path, minutes_left=10)
    run_stage(ctx, _spec("s3_long", lambda c: {}, est=30, cap=60, reserve=5))
    assert json.loads((tmp_path / "s3_long" / "stage_manifest.json").read_text())["status"] == "skipped_time"


def test_estimate_test_minutes_scales_val_time(tmp_path):
    ctx = _ctx(tmp_path)
    (tmp_path / "results").mkdir()
    record = {"split": "val", "tag": "sft_A", "strategy": "sft", "seconds": 60.0, "rows": 20}
    (tmp_path / "results" / "gen_stats.jsonl").write_text(json.dumps(record) + "\n")
    assert estimate_test_minutes(ctx, "sft_A", ["sft"]) == pytest.approx(60 * 20 / 20 / 2 / 60 + 3)
    assert estimate_test_minutes(ctx, "sft_A", ["sft", "sc_sft"]) is None


def test_s6_copies_fallback_when_no_test_run_succeeds(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path)
    (tmp_path / "submission_fallback.csv").write_text("id,answer\na,1\n")
    monkeypatch.setattr(pipeline, "run_on_test", lambda *args, **kwargs: [])
    info = pipeline.s6_final(ctx)
    assert info["single"] == "copy of submission_fallback.csv"
    assert (tmp_path / "submission_single.csv").read_text() == "id,answer\na,1\n"
    assert (tmp_path / "submission_sc.csv").read_text() == "id,answer\na,1\n"
    assert info["single_chain"] == ["mamay__cot"]


def test_s6_writes_valid_zero_files_as_last_resort(tmp_path, monkeypatch):
    try:
        resolve_data_dir()
    except FileNotFoundError:
        pytest.skip("data not available")
    ctx = _ctx(tmp_path)
    monkeypatch.setattr(pipeline, "run_on_test", lambda *args, **kwargs: [])
    with pytest.raises(pipeline.StageError):
        pipeline.s6_final(ctx)
    for name in ("submission_single.csv", "submission_sc.csv"):
        frame = pd.read_csv(tmp_path / name, dtype=str)
        assert len(frame) == SMOKE.test_rows and set(frame["answer"]) == {"0"}


def test_sc_candidate_matches_the_single_config():
    accs = {"sft_A__sft": 0.90, "sft_A__sc_sft": 0.92, "sft_B__sc_sft": 0.99, "mamay__pot": 0.8, "mamay__cot_pot": 0.85}
    name, gain = pipeline.sc_candidate(accs, "sft_A__sft")
    assert name == "sft_A__sc_sft" and gain == pytest.approx(0.02)
    assert pipeline.sc_candidate(accs, "mamay__pot")[0] == "mamay__cot_pot"
    assert pipeline.sc_candidate(accs, None) == (None, 0.0)


@pytest.mark.parametrize(("sc_acc", "runs_sc"), [(0.91, False), (0.91 + 1e-12, False), (0.9134, True)])
def test_s6_runs_test_sc_only_for_a_clear_val_gain(tmp_path, monkeypatch, sc_acc, runs_sc):
    # 300 val rows: +3 rows = exactly 1 point (skipped), +4 rows = 1.33 points (run)
    for name, acc in (("sft_A__sft", 0.90), ("sft_A__sc_sft", sc_acc)):
        _metrics(tmp_path, name, acc)
    produced = []
    monkeypatch.setattr(pipeline, "runtime_for", lambda ctx, tag: {"model": "mamay", "spec": "hf:float16res"})
    monkeypatch.setattr(pipeline, "_produce", lambda ctx, name, filename, info: produced.append(name) or
                        (tmp_path / filename).write_text("id,answer\na,1\n") or True)
    info = pipeline.s6_final(_ctx(tmp_path))
    assert info["single"] == "sft_A__sft"
    assert produced == (["sft_A__sft", "sft_A__sc_sft"] if runs_sc else ["sft_A__sft"])
    assert info["sc"] == ("sft_A__sc_sft" if runs_sc else "copy of submission_single.csv")
    assert (tmp_path / "submission_sc.csv").exists()


def test_upload_tag_prefers_the_submitted_adapter(tmp_path, monkeypatch):
    accs = {"sft_A__sft": 0.98, "sft_B__sft": 0.96, "sft_B__sc_sft": 0.99}
    monkeypatch.setattr(pipeline, "runtime_for", lambda ctx, tag: {"model": "gemma", "adapter": "x"})
    ctx = _ctx(tmp_path)
    assert pipeline.upload_tag(ctx, accs) == "sft_A"  # best greedy run when no s6 manifest exists
    (tmp_path / "s6b_refresh").mkdir()
    (tmp_path / "s6b_refresh" / "stage_manifest.json").write_text(json.dumps({"info": {"single": "sft_B__sft"}}))
    assert pipeline.upload_tag(ctx, accs) == "sft_B"


def test_find_run_root_handles_nested_kaggle_inputs(tmp_path):
    run = tmp_path / "input" / "notebook-output" / "working"
    (run / "results").mkdir(parents=True)
    (run / "results" / "summary.json").write_text("{}")
    assert pipeline.find_run_root(tmp_path / "input") == run
    assert pipeline.find_run_root(tmp_path / "input" / "missing") is None


def test_round2_run_never_becomes_submission_single(tmp_path, monkeypatch):
    for name, acc in (("sft_A__sft", 0.98), ("sft_C__sft", 0.99)):
        _metrics(tmp_path, name, acc)
    assert "sft_C__sft" not in pipeline.round1_accuracies(_ctx(tmp_path))
    produced = []
    monkeypatch.setattr(pipeline, "runtime_for", lambda ctx, tag: {"model": "gemma", "spec": "hf:float16res"})
    monkeypatch.setattr(pipeline, "_produce", lambda ctx, name, filename, info: produced.append(name) or
                        (tmp_path / filename).write_text("id,answer\na,1\n") or True)
    assert pipeline.s6_final(_ctx(tmp_path))["single"] == "sft_A__sft"


def test_runtime_for_reads_the_round2_manifest(tmp_path):
    run = {"base": "gemma", "status": "completed", "precision": "float16res", "adapter": "a/sft_C/final"}
    (tmp_path / "r3_sft_c").mkdir()
    (tmp_path / "r3_sft_c" / "stage_manifest.json").write_text(json.dumps({"info": {"runs": {"sft_C": run}}}))
    assert pipeline.runtime_for(_ctx(tmp_path), "sft_C") == {"model": "gemma", "spec": "hf:float16res",
                                                             "adapter": "a/sft_C/final"}
    assert pipeline.runtime_for(_ctx(tmp_path), "sft_A") is None


def test_r5_skips_test_when_c_is_rejected(tmp_path, monkeypatch):
    (tmp_path / "r4_eval_c").mkdir()
    (tmp_path / "r4_eval_c" / "stage_manifest.json").write_text(
        json.dumps({"info": {"decision": {"accepted": False}}}))
    ctx = _ctx(tmp_path)
    ctx.smoke = False
    monkeypatch.setattr(pipeline, "run_on_test", lambda *a: pytest.fail("test must not run"))
    assert pipeline.r5_round2(ctx)["accepted"] is False
    assert not (tmp_path / "submission_round2.csv").exists()


def test_teacher_job_is_skipped_once_finished(tmp_path, monkeypatch):
    (tmp_path / "teacher_x_passrate.csv").write_text("skill,n,solved,pass_rate\n")
    monkeypatch.setattr(pipeline, "run_job", lambda *a, **k: pytest.fail("must not rerun"))
    assert pipeline.teacher_job(_ctx(tmp_path), tmp_path, "x", [], ["hf:float16"], gpu=0)


def test_r5_forced_run_marks_the_file_as_rejected_candidate(tmp_path, monkeypatch):
    checks = {"weak_rows_gain_at_least_2": True, "no_skill_loses_more_than_1_row": False}
    decision = {"accepted": False, "checks": checks}
    (tmp_path / "r4_eval_c").mkdir()
    (tmp_path / "r4_eval_c" / "stage_manifest.json").write_text(json.dumps({"info": {"decision": decision}}))
    (tmp_path / "submission_single.csv").write_text("id,answer\na,1\n")
    ctx = _ctx(tmp_path)
    ctx.smoke = False
    written = []
    monkeypatch.setenv("HW4_ROUND2_FORCE_TEST", "1")
    monkeypatch.setattr(pipeline, "runtime_for", lambda ctx, tag: {"model": "gemma", "spec": "hf:float16res"})
    monkeypatch.setattr(pipeline, "run_on_test", lambda ctx, runtime, tag, strategies: ["sft"])
    monkeypatch.setattr(pipeline, "write_submission", lambda ctx, tag, strategy, name: written.append((tag, name)))
    info = pipeline.r5_round2(ctx)
    assert info["status"] == "candidate, rejected by rule: no_skill_loses_more_than_1_row"
    assert info["forced"] and not info["accepted"]
    assert written == [("sft_C", "submission_round2.csv")]
    assert (tmp_path / "submission_single.csv").read_text() == "id,answer\na,1\n"
