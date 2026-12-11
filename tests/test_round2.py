import pandas as pd

from hw4.round2 import assemble_sft_c, decide, merge_samples, per_skill_counts


def _rec(pid, skill, program, text="Пояснення."):
    return {"id": pid, "skill": skill, "target": f"{text}\n```python\n{program}\n```"}


def _frame(rows):
    """rows: (id, skill, correct)"""
    return pd.DataFrame(rows, columns=["id", "skill", "correct"])


def test_merge_samples_keeps_distinct_programs_shortest_first():
    records = [_rec("p", "S", "print(1 + 1)", "Довше пояснення."), _rec("p", "S", "print(1 + 1)"),
               _rec("p", "S", "print(2 * 1)"), _rec("p", "S", "print(4 // 2)"), _rec("q", "S", "print(3)")]
    merged = merge_samples(records, keep=2)
    assert [r["id"] for r in merged] == ["p", "p", "q"]
    assert merged[0]["target"].startswith("Пояснення.")


def test_assemble_sft_c_replaces_weak_skill_part_and_counts():
    sources = {
        "real": [_rec("a", "AVG", "print(1)"), _rec("w", "N-ROUND", "print(round(1))")],
        "weak_real": [_rec("w", "N-ROUND", "print(round(1))"), _rec("w", "N-ROUND", "print(int(1))")],
        "rational_real": [_rec("u", "F-MIXED", "print(7 // 2)")],
        "targeted": [_rec("t1", "D-MUL10", "print(1)")],
        "rational_targeted": [],
    }
    records, counts = assemble_sft_c(sources, weak_keep=3)
    assert len(records) == 5
    table = counts.set_index(["part", "skill"])["examples"].to_dict()
    assert table == {("real", "AVG"): 1, ("real_weak", "N-ROUND"): 2, ("rational_real", "F-MIXED"): 1,
                     ("targeted", "D-MUL10"): 1}


def test_per_skill_counts():
    a = _frame([("1", "X", True), ("2", "X", False), ("3", "Y", True)])
    c = _frame([("1", "X", True), ("2", "X", True), ("3", "Y", False)])
    table = per_skill_counts(a, c).set_index("skill")
    assert table.loc["X", "c_minus_a"] == 1 and table.loc["Y", "c_minus_a"] == -1


def _val(a_wrong: dict, c_wrong: dict, n_per_skill=10):
    """Rows for skills AVG, N-ROUND, D-MUL10 (n each); ``*_wrong`` = wrong rows per skill."""
    rows_a, rows_c = [], []
    for skill in ("AVG", "N-ROUND", "D-MUL10"):
        for i in range(n_per_skill):
            rows_a.append((f"{skill}{i}", skill, i >= a_wrong.get(skill, 0)))
            rows_c.append((f"{skill}{i}", skill, i >= c_wrong.get(skill, 0)))
    return _frame(rows_a), _frame(rows_c)


def test_accepts_weak_gain_of_two_with_one_row_lost_elsewhere():
    a, c = _val({"N-ROUND": 3, "D-MUL10": 1}, {"N-ROUND": 1, "D-MUL10": 0, "AVG": 1})
    decision = decide(a, c, None, None)
    assert decision.accepted and all(decision.checks.values())
    assert decision.facts["weak_gain_rows"] == 3 and decision.facts["val_gain_rows"] == 2


def test_rejects_weak_gain_of_one():
    a, c = _val({"N-ROUND": 2}, {"N-ROUND": 1})
    decision = decide(a, c, None, None)
    assert not decision.accepted and not decision.checks["weak_rows_gain_at_least_2"]


def test_rejects_a_skill_that_loses_two_rows():
    a, c = _val({"N-ROUND": 3, "D-MUL10": 2}, {"N-ROUND": 0, "D-MUL10": 0, "AVG": 2})
    decision = decide(a, c, None, None)
    assert decision.checks["weak_rows_gain_at_least_2"]
    assert not decision.checks["no_skill_loses_more_than_1_row"] and not decision.accepted


def test_rejects_two_rows_lost_overall():
    # weak skill +2, four other skills -1 each: no skill loses more than 1, but C is 2 rows behind overall
    skills = ["N-ROUND", "AVG", "G-VOL", "U-LEN", "WORD-1"]
    a = _frame([(f"{s}{i}", s, not (s == "N-ROUND" and i < 2)) for s in skills for i in range(10)])
    c = _frame([(f"{s}{i}", s, not (s != "N-ROUND" and i < 1)) for s in skills for i in range(10)])
    decision = decide(a, c, None, None)
    assert decision.checks["weak_rows_gain_at_least_2"] and decision.checks["no_skill_loses_more_than_1_row"]
    assert decision.facts["val_gain_rows"] == -2
    assert not decision.checks["val_correct_C_at_least_A_minus_1"] and not decision.accepted


def test_synthetic_holdout_is_reported_but_not_decisive():
    a, c = _val({"N-ROUND": 2}, {"N-ROUND": 0})
    synth_a = _frame([(f"h{i}", "N-ROUND", True) for i in range(4)])
    synth_c = _frame([(f"h{i}", "N-ROUND", i > 0) for i in range(4)])
    decision = decide(a, c, synth_a, synth_c)
    assert decision.accepted and decision.facts["synthetic_holdout"]["C"]["correct"] == 3


def test_compares_a_on_the_rows_of_c_only():
    a, c = _val({"N-ROUND": 2}, {"N-ROUND": 0})
    a_extra = pd.concat([a, _frame([("x", "AVG", False)])])
    assert decide(a_extra, c, None, None).facts["val"]["A"]["n"] == len(c)
