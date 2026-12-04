"""12단계 집계 규칙과 인수 테스트(AT-01·02·03·05·06) 중 집계 부분."""
import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reviewtrace.aggregate import aggregate, connect, input_hash, load_pred, record_review, result_hash  # noqa: E402

FIELDS = ["review_id", "period", "day", "language", "labels", "other_note", "status", "confidence",
          "sarcasm_suspected", "evidence_ok", "schema_ok", "error_code"]


def make(tmp_path, spec):
    """spec: [(개수, labels, status)] → 예측 CSV 를 만들어 넣은 연결."""
    rows, i = [], 0
    for n, labels, status in spec:
        for _ in range(n):
            i += 1
            rows.append({"review_id": str(1000 + i), "period": "A", "day": "2025-10-20", "language": "english",
                         "labels": labels, "other_note": "", "status": status, "confidence": 0.9,
                         "sarcasm_suspected": 0, "evidence_ok": 1, "schema_ok": int(status != "failed"),
                         "error_code": ""})
    p = tmp_path / "pred.csv"
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    con = connect()
    load_pred(con, p, "t")
    return con


def ids_where(con, labels, status):
    return [r[0] for r in con.execute("SELECT review_id FROM current WHERE labels = ? AND status = ? ORDER BY review_id",
                                      [labels, status]).fetchall()]


def test_denominators_and_failed_excluded(tmp_path):
    con = make(tmp_path, [(40, "T03", "auto_confirmed"), (5, "", "auto_confirmed"),
                          (10, "T03", "pending_review"), (3, "", "failed")])
    r = aggregate(con, 30)
    assert r["total"] == 58
    assert r["confirmed"]["denominator"] == 45 and r["confirmed"]["counts"]["T03"] == 40
    assert r["all_inclusive"]["denominator"] == 55 and r["all_inclusive"]["counts"]["T03"] == 50
    assert r["badge"]["unresolved"] == {"pending_review": 10, "on_hold": 0, "failed": 3, "n": 13, "share": round(13 / 58, 4)}


def test_at01_human_corrected_adds_type(tmp_path):
    con = make(tmp_path, [(35, "T03", "auto_confirmed"), (1, "T04", "pending_review")])
    before = aggregate(con, 30)
    rid = ids_where(con, "T04", "pending_review")[0]
    ev = record_review(con, rid, "human_corrected", "장민수", labels=["T04", "T05"])
    after = aggregate(con, 30)
    assert after["confirmed"]["counts"].get("T05", 0) == before["confirmed"]["counts"].get("T05", 0) + 1
    assert after["confirmed"]["counts"].get("T04", 0) == before["confirmed"]["counts"].get("T04", 0) + 1
    assert after["status"].get("pending_review", 0) == before["status"]["pending_review"] - 1
    assert ev["prev_status"] == "pending_review" and ev["prev_labels"] == "T04"
    row = con.execute("SELECT worker, prev_status, prev_labels FROM review_events").fetchone()
    assert row == ("장민수", "pending_review", "T04")


def test_at02_different_top3_is_unstable(tmp_path):
    con = make(tmp_path, [(60, "T03", "auto_confirmed"), (40, "T07", "auto_confirmed"), (35, "T06", "auto_confirmed"),
                          (31, "T08", "auto_confirmed"), (20, "T08", "pending_review")])
    r = aggregate(con, 30)
    assert r["confirmed"]["top3"] == ["T03", "T06", "T07"]
    assert r["all_inclusive"]["top3"] == ["T03", "T07", "T08"]
    assert not r["badge"]["stable"] and "구성 다름" in r["badge"]["reasons"]


def test_at03_confirming_pending_makes_stable(tmp_path):
    con = make(tmp_path, [(60, "T03", "auto_confirmed"), (40, "T07", "auto_confirmed"), (35, "T06", "auto_confirmed"),
                          (25, "T08", "auto_confirmed"), (20, "T08", "pending_review")])
    assert not aggregate(con, 30)["badge"]["stable"]
    for rid in ids_where(con, "T08", "pending_review"):
        record_review(con, rid, "human_confirmed", "장민수")
    r = aggregate(con, 30)
    assert r["confirmed"]["top3"] == r["all_inclusive"]["top3"] == ["T03", "T07", "T08"]
    assert r["badge"]["stable"]


def test_at05_on_hold(tmp_path):
    con = make(tmp_path, [(60, "T03", "auto_confirmed"), (40, "T07", "auto_confirmed"), (35, "T06", "auto_confirmed"),
                          (2, "T02", "pending_review")])
    before = aggregate(con, 30)
    rid = ids_where(con, "T02", "pending_review")[0]
    record_review(con, rid, "on_hold", "장민수", note="원문 확인 필요")
    after = aggregate(con, 30)
    assert after["confirmed"]["counts"].get("T02", 0) == before["confirmed"]["counts"].get("T02", 0)
    assert after["all_inclusive"]["counts"]["T02"] == before["all_inclusive"]["counts"]["T02"]
    assert after["status"]["on_hold"] == 1
    assert after["badge"]["label"] == before["badge"]["label"]


def test_at06_insufficient_and_tie(tmp_path):
    con = make(tmp_path, [(60, "T03", "auto_confirmed"), (40, "T07", "auto_confirmed"), (35, "T06", "auto_confirmed"),
                          (35, "T08", "auto_confirmed"), (12, "T09", "auto_confirmed")])
    r = aggregate(con, 30)
    assert "T09" in r["confirmed"]["insufficient"] and all(t != "T09" for t, _ in r["confirmed"]["ranked"])
    assert r["confirmed"]["tie_3_4"] and "3·4위 동률" in r["badge"]["reasons"]


def test_other_warning(tmp_path):
    con = make(tmp_path, [(60, "T03", "auto_confirmed"), (40, "T07", "auto_confirmed"), (31, "T06", "auto_confirmed"),
                          (33, "T10", "auto_confirmed")])
    assert aggregate(con, 30)["other_warning"] == "게임 외 사유 33건"


def test_r02_same_input_same_numbers(tmp_path):
    spec = [(40, "T03", "auto_confirmed"), (10, "T07;T03", "pending_review")]
    a, b = make(tmp_path, spec), make(tmp_path, spec)
    assert input_hash(a) == input_hash(b)
    assert result_hash(aggregate(a, 30)) == result_hash(aggregate(b, 30))


def test_corrected_requires_labels(tmp_path):
    con = make(tmp_path, [(1, "T03", "pending_review")])
    rid = ids_where(con, "T03", "pending_review")[0]
    with pytest.raises(ValueError):
        record_review(con, rid, "human_corrected", "장민수")
    with pytest.raises(ValueError):
        record_review(con, rid, "deleted", "장민수")
