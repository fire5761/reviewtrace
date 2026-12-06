import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reviewtrace.h1 import top3, verdict  # noqa: E402


def test_verdict_zones():
    assert verdict(0.80, 0.30)["code"] == "success"
    assert verdict(0.74, 0.30)["code"] == "maintain"  # 0.75 미만이지만 B+0.05 이상
    assert verdict(0.70, 0.62)["code"] == "maintain"  # 0.75 이상이 아니고 B+0.10 미만
    assert verdict(0.34, 0.30)["code"] == "stop"
    v = verdict(0.5, 0.3)
    assert v["success_line"] == 0.75 and v["stop_line"] == 0.35
    assert verdict(0.5, 0.7)["success_line"] == 0.8


def test_top3_order_and_ties():
    assert top3({"T03": 50, "T07": 10, "T06": 10, "T08": 3}, ["T03", "T06", "T07", "T08"]) == ["T03", "T06", "T07"]
    assert top3({"T03": 5}, ["T03", "T06"]) == ["T03"]
