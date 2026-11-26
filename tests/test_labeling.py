import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reviewtrace.labeling import (make_row, parse_guide, read_labels, recheck_entry, validate,  # noqa: E402
                                  write_labels)

ROOT = Path(__file__).resolve().parents[1]
IDS = {f"T{i:02d}" for i in range(1, 11)}
NOTES = ["게임외", "할인요청", "현지화", "분류불가"]


def test_guide_has_all_types_with_boundary():
    g = parse_guide((ROOT / "docs" / "type_definition_v0.1.md").read_text(encoding="utf-8"))
    assert set(g) == IDS
    assert all(v["boundary"] for v in g.values())


def test_validate_rules():
    assert validate([], False, "", IDS, NOTES) is not None          # 아무것도 안 고름
    assert validate([], True, "", IDS, NOTES) is None               # labels = []
    assert validate(["T01"], True, "", IDS, NOTES) is not None      # 유형 + 없음 동시
    assert validate(["T10"], False, "", IDS, NOTES) is not None     # 기타 사유 없음
    assert validate(["T10"], False, "현지화", IDS, NOTES) is None
    assert validate(["T01", "T02"], False, "", IDS, NOTES) is None


def test_row_format_and_roundtrip(tmp_path):
    item = {"review_id": "123", "split": "dev"}
    r = make_row(item, ["T02", "T01", "T01"], "현지화", True, "v0.1", "2026-11-26T00:00:00+00:00", 12.34)
    assert r["labels"] == "T01;T02" and r["other_note"] == "" and r["uncertain"] == 1 and r["seconds"] == 12.3
    p = tmp_path / "x.csv"
    write_labels(p, {"123": r}, ["999", "123"])
    back = read_labels(p)
    assert back["123"]["labels"] == "T01;T02" and back["123"]["split"] == "dev"


def test_recheck_entry_keeps_first_before_and_flags_change():
    before = {"review_id": "1", "labels": "T03", "other_note": ""}
    after1 = {"labels": "T03;T07", "other_note": ""}
    e1 = recheck_entry(None, before, after1, 1500, 30.0, "t1")
    assert e1["changed"] == 1 and e1["before_labels"] == "T03" and e1["after_labels"] == "T03;T07"
    # 같은 리뷰를 다시 고쳐 원래대로 돌리면 changed 0, before 는 처음 값 유지, 시간은 더해진다
    e2 = recheck_entry(e1, {"review_id": "1", "labels": "T03;T07", "other_note": ""},
                       {"labels": "T03", "other_note": ""}, 1500, 10.0, "t2")
    assert e2["before_labels"] == "T03" and e2["changed"] == 0 and e2["recheck_seconds"] == 40.0
