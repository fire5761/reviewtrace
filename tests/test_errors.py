"""14주차-2 오류 분해: 손실 합 = 1 - macro, 오탐·누락 출처, 방향, 한 건의 무게."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reviewtrace.errors import breakdown, direction, fn_sinks, fp_sources, one_review_effect  # noqa: E402
from reviewtrace.evaluate import evaluate  # noqa: E402

JT = ["T03", "T06", "T08"]
GOLD = {"1": {"T03"}, "2": {"T03", "T08"}, "3": set(), "4": {"T06"}, "5": {"T03"}, "6": {"T08"}}
PRED = {"1": {"T03", "T06"}, "2": {"T03"}, "3": {"T06"}, "4": {"T06"}, "5": {"T03", "T08"}, "6": {"T03"}}
IDS = sorted(GOLD)


def test_losses_sum_to_one_minus_macro():
    b = breakdown(GOLD, PRED, IDS, JT)
    assert abs(b["macro_f1"] - evaluate(GOLD, PRED, IDS, JT)["macro_f1"]) < 1e-3
    assert abs(sum(v["loss"] for v in b["per_type"].values()) - (1 - b["macro_f1"])) < 1e-3
    for v in b["per_type"].values():
        assert abs(v["loss"] - v["loss_fp"] - v["loss_fn"]) < 1e-3


def test_fp_sources_and_fn_sinks():
    f = fp_sources(GOLD, PRED, IDS, "T06", JT)
    assert (f["fp"], f["gold_empty"], f["gold_other"]) == (2, 1, 1) and f["gold_types_of_other"] == {"T03": 1}
    n = fn_sinks(GOLD, PRED, IDS, "T08", JT)
    assert (n["fn"], n["pred_empty"], n["pred_other"]) == (2, 0, 2) and n["pred_types_instead"] == {"T03": 2}


def test_direction_and_one_review_effect():
    assert direction(15, 10) == "과다 예측" and direction(6, 10) == "누락" and direction(9, 10) == "수는 비슷(혼동)"
    assert direction(3, 0) == "정답 없음"
    e = one_review_effect(GOLD, PRED, IDS, JT)
    assert e["T08"] > 0 and e["T06"] > 0
