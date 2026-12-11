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
