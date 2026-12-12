import json

from hw4.hf_upload import DataSource, data_sources, render_card

META = {"config": {"rank": 16, "alpha": 32, "data": ["/kaggle/working/s3_teacher/teacher_real.jsonl"]},
        "steps": 284, "skipped_steps": 4, "status": "completed", "minutes": 30.6}


def test_data_sources_counts_examples_and_problems(tmp_path):
    rows = [{"id": "a"}, {"id": "a"}, {"id": "b"}]
    (tmp_path / "teacher_real.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert data_sources(META, tmp_path) == [DataSource("teacher_real.jsonl", 3, 2)]
    assert data_sources(META, tmp_path / "missing") == [DataSource("teacher_real.jsonl", -1, -1)]


def test_card_states_both_accuracies_and_data():
    card = render_card("repo", "gemma", META, 0.98, 0.9767, [DataSource("teacher_real.jsonl", 2264, 1162)])
    assert "google/gemma-3-4b-it" in card
    assert "greedy decoding: 0.9800" in card and "majority vote): 0.9767" in card
    assert "2264 examples from 1162 problems" in card and "Synthetic: not used." in card
    assert "284 (4 skipped" in card
    synth = render_card("repo", "gemma", META, None, None, [DataSource("teacher_synth.jsonl", 10, 10)])
    assert "exact arithmetic" in synth and "greedy decoding: n/a" in synth


def test_card_for_run_c_lists_parts_and_rejection():
    import pandas as pd

    counts = pd.DataFrame({"part": ["targeted", "real"], "skill": ["N-ROUND", "AVG"], "examples": [5, 7],
                           "problems": [5, 4]})
    side = {"correct": 1, "n": 1}
    decision = {
        "accepted": False, "checks": {"weak_rows_gain_at_least_2": True, "no_skill_loses_more_than_1_row": False},
        "val": {"A": {"correct": 294, "n": 300}, "C": {"correct": 296, "n": 300},
                "paired": {"only_A_right": 3, "only_C_right": 5}},
        "weak_val": {"skills": ["N-ROUND"], "A": side, "C": side},
        "synthetic_holdout": None,
        "per_skill_val": [{"skill": "N-DIVREM", "n": 11, "a_correct": 11, "c_correct": 8, "c_minus_a": -3}],
    }
    card = render_card("repo-c", "gemma", META, 0.9867, None, [], counts, decision)
    assert card.index("- real (7 examples from 4 problems") < card.index("- targeted (5 examples")
    assert "own generators written from scratch" in card and "total: 12 examples" in card
    assert "N-DIVREM 8/11 vs 11/11" in card
    assert "rejected (failed check: no_skill_loses_more_than_1_row)" in card
