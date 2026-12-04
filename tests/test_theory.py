"""The formulas of the normative section against a simulated world in which
the assumptions hold exactly."""
from fsyc.theory_check import check


def test_formulas_match_simulation():
    rows = check(N=400_000, seed=1)
    assert len(rows) >= 40
    for r in rows:
        assert abs(r["theory"] - r["simulated"]) < 0.01, r
