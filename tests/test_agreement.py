import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reviewtrace.agreement import cohen_kappa, compare, timing  # noqa: E402


def row(labels, unc="0", note="", sec="10"):
    return {"labels": labels, "uncertain": unc, "other_note": note, "seconds": sec}


def test_kappa_values():
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert cohen_kappa([0, 0, 0], [0, 0, 0]) is None
    # 고전 예: po=0.7, pa=pb=0.5 → pe=0.5 → κ=0.4
    a = [1] * 5 + [0] * 5
    b = [1, 1, 1, 0, 0, 1, 1, 0, 0, 0]
    assert abs(cohen_kappa(a, b) - ((0.6 - 0.5) / 0.5)) < 1e-9


def test_compare_rules():
    first = {str(i): row("T03") for i in range(8)}
    first.update({"8": row("T07;T03", unc="1"), "9": row(""), "10": row("T10", note="현지화")})
    second = {str(i): row("T03") for i in range(6)}
    second.update({"6": row("T07"), "7": row("T07"), "8": row("T03"), "9": row(""),
                   "10": row("T10", note="현지화")})
    r = compare(first, second)
    assert r["n"] == 11
    assert r["per_type"]["T03"]["judgeable"] and r["per_type"]["T03"]["first"] == 9
    assert not r["per_type"]["T07"]["judgeable"]  # 1건, 2건 → 지지도 부족
    assert r["per_type"]["T03"]["below_threshold"]
    assert r["other_note_agree"] == "1/1"
    assert len(r["disagreements"]) == 3 and r["uncertain_disagree"] == 1
    assert "T03" in r["below_threshold_types"]


def test_timing():
    t = timing({"1": row("T03", sec="10"), "2": row("", sec="30")}, {"1": row("T03", sec="5"), "2": row("", sec="15")})
    assert t["first_mean"] == 20 and t["relabel_total"] == 20
