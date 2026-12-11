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


def _val(weak_a_right, weak_c_right, other_c_right=True, n_other=98):
    """2 weak rows + n_other other rows; A gets the weak rows given, C likewise."""
    other_a = [(f"o{i}", "AVG", True) for i in range(n_other)]
    other_c = [(f"o{i}", "AVG", other_c_right or i > 0) for i in range(n_other)]
    weak = [("w1", "N-ROUND"), ("w2", "N-ROUND")]
    a = _frame(other_a + [(i, s, k < weak_a_right) for k, (i, s) in enumerate(weak)])
    c = _frame(other_c + [(i, s, k < weak_c_right) for k, (i, s) in enumerate(weak)])
    return a, c


def _synth(a_right, c_right, n=4):
    return (_frame([(f"h{i}", "N-ROUND", i < a_right) for i in range(n)]),
            _frame([(f"h{i}", "N-ROUND", i < c_right) for i in range(n)]))


def test_accepts_weak_gain():
    a, c = _val(weak_a_right=1, weak_c_right=2)
    decision = decide(a, c, *_synth(2, 2))
    assert decision.accepted and all(decision.checks.values())
    assert decision.facts["val"]["paired"]["only_C_right"] == 1


def test_rejects_low_val_accuracy():
    a, c = _val(weak_a_right=0, weak_c_right=1, n_other=10)  # C: 11/12 < 0.98
    assert not decide(a, c, *_synth(2, 2)).checks["val_acc_C_at_least_0.980"]


def test_rejects_a_skill_that_loses_rows():
    a, c = _val(weak_a_right=1, weak_c_right=2, other_c_right=False)
    decision = decide(a, c, *_synth(2, 2))
    assert not decision.accepted and not decision.checks["no_skill_loses_rows"]


def test_equal_weak_rows_need_a_synthetic_gain():
    a, c = _val(weak_a_right=2, weak_c_right=2)
    assert decide(a, c, *_synth(2, 3)).accepted
    assert not decide(a, c, *_synth(3, 3)).accepted
    assert not decide(a, c, None, None).accepted


def test_compares_a_on_the_rows_of_c_only():
    a, c = _val(weak_a_right=1, weak_c_right=2)
    a_extra = pd.concat([a, _frame([("x", "AVG", False)])])
    assert decide(a_extra, c, *_synth(2, 2)).facts["val"]["A"]["n"] == len(c)
