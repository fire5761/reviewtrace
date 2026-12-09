"""13주차-1: 키워드 잠정 라벨과 사람 검토 기준 집계."""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reviewtrace.aggregate import aggregate, connect, load_pred  # noqa: E402
from reviewtrace.provisional import PRED_FIELDS, keyword_rows, seed_human_labels  # noqa: E402


class FakeKC:
    min_hits = 1

    def hits(self, text):
        return {t: text.count(t) for t in ("T03", "T07") if t in text}


def llm(i, period="A", labels="T06", status="auto_confirmed"):
    return {"review_id": str(i), "period": period, "day": "2025-10-20", "language": "english",
            "labels": labels, "status": status, "confidence": "0.95"}


def load(tmp_path, rows):
    p = tmp_path / "kw.csv"
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PRED_FIELDS)
        w.writeheader()
        w.writerows(rows)
    con = connect()
    load_pred(con, p, "kw")
    return con


def test_keyword_rows_all_pending_and_llm_kept_as_reference():
    rows, missing = keyword_rows([llm(1), llm(2, status="failed", labels=""), llm(3)],
                                 {"1": "T03 T03 T07", "2": "nothing"}, FakeKC())
    assert missing == ["3"]
    assert [r["status"] for r in rows] == ["pending_review", "pending_review"]
    assert rows[0]["labels"] == "T03;T07" and rows[0]["kw_hits"] == "T03:2;T07:1"
    assert rows[1]["labels"] == "" and rows[1]["llm_status"] == "failed"
    assert rows[0]["llm_labels"] == "T06" and rows[0]["llm_status"] == "auto_confirmed"


def test_confirmed_basis_is_human_only(tmp_path):
    text = {str(i): "T03" for i in range(40)}
    rows, _ = keyword_rows([llm(i) for i in range(40)], text, FakeKC())
    con = load(tmp_path, rows)
    r = aggregate(con, 30)
    assert r["confirmed"]["denominator"] == 0 and r["all_inclusive"]["counts"]["T03"] == 40
    assert r["badge"]["label"] == "순위 미확정" and "순위 대상 3개 미만" in r["badge"]["reasons"]


def test_seed_confirms_or_corrects_once(tmp_path):
    text = {"1": "T03", "2": "T03", "3": "T07"}
    rows, _ = keyword_rows([llm(i) for i in (1, 2, 3)], text, FakeKC())
    con = load(tmp_path, rows)
    gold = [{"review_id": "1", "labels": "T03", "other_note": ""},
            {"review_id": "2", "labels": "T08;T03", "other_note": ""},
            {"review_id": "3", "labels": "", "other_note": ""},
            {"review_id": "9", "labels": "T01", "other_note": ""}]
    s = seed_human_labels(con, gold)
    assert s == {"skipped": False, "human_confirmed": 1, "human_corrected": 2, "not_found": 1}
    cur = dict(con.execute("SELECT review_id, labels FROM current").fetchall())
    assert cur == {"1": "T03", "2": "T03;T08", "3": ""}
    r = aggregate(con, 1)
    assert r["confirmed"]["denominator"] == 3 and r["confirmed"]["counts"] == {"T03": 2, "T08": 1}
    assert seed_human_labels(con, gold)["skipped"] is True
    assert con.execute("SELECT count(*) FROM review_events").fetchone()[0] == 3


def test_config_v2_says_human_only():
    cfg = json.loads((Path(__file__).resolve().parents[1] / "config" / "aggregation_v2.json").read_text(encoding="utf-8"))
    assert cfg["confirmed_basis"] == "human_confirmed + human_corrected" and cfg["min_sample"] == 30
