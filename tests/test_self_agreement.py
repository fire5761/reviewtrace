"""14주차-2 사람 자기 일치도: 판정 경계, 대칭성, 입력 검사, 보고서."""
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reviewtrace.agreement import ceiling_verdict, unstable_types  # noqa: E402
from reviewtrace.evaluate import bootstrap_macro, evaluate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("w14sa", ROOT / "scripts" / "w14_self_agreement.py")
w14sa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w14sa)

JT = ["T03", "T06", "T07", "T08"]
FIELDS = ["review_id", "split", "labels", "other_note", "uncertain", "guide_version", "labeled_at", "seconds"]


def test_verdict_boundaries():
    assert ceiling_verdict(0.75)["label"] == "목표 유지"
    assert ceiling_verdict(0.7499)["label"] == "목표 재설정"
    assert ceiling_verdict(0.60)["label"] == "목표 재설정"
    assert ceiling_verdict(0.5999)["label"] == "정의서 정리 먼저"
    assert unstable_types({"T03": 0.9, "T06": 0.59, "T07": 0.6}) == ["T06"]


def test_f1_symmetric_and_bootstrap_identity():
    a = {"1": {"T03"}, "2": {"T06", "T03"}, "3": set(), "4": {"T07"}, "5": {"T08"}}
    b = {"1": {"T03"}, "2": {"T06"}, "3": {"T07"}, "4": {"T07"}, "5": set()}
    ids = sorted(a)
    assert evaluate(a, b, ids, JT)["macro_f1"] == evaluate(b, a, ids, JT)["macro_f1"]
    big = {str(i): ({"T03"} if i % 2 else set()) for i in range(40)}
    same = bootstrap_macro(big, big, sorted(big), ["T03"], n=200)
    assert same["macro_f1"] == 1.0 and same["ci95"] == [1.0, 1.0]


def _write(p: Path, rows: list[dict]):
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def _row(i, labels, at, gv="v0.2"):
    return {"review_id": str(i), "split": "holdout", "labels": labels, "other_note": "", "uncertain": 0,
            "guide_version": gv, "labeled_at": at, "seconds": 10.0}


def test_check_inputs_blocks_bad_relabel(tmp_path):
    first_p = tmp_path / "first.csv"
    _write(first_p, [_row(1, "T03", "2026-12-14T14:00:00+00:00"), _row(2, "T06", "2026-12-14T14:01:00+00:00")])
    sha = hashlib.sha256(first_p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    fz = tmp_path / "freeze.json"
    fz.write_text(json.dumps({"sha256": sha}), encoding="utf-8")
    cfg = {"plan_fixed_at": "2026-12-14T16:30:00+00:00", "guide_version": "v0.2"}
    first = w14sa.rows(first_p)
    ok = {"1": _row(1, "T03", "2026-12-16T01:00:00+00:00"), "2": _row(2, "", "2026-12-16T01:01:00+00:00")}
    assert w14sa.check_inputs(first, ok, cfg, first_p, fz) == []
    # 미완료, 기준 고정 전 저장, 정의서 버전 다름
    bad = {"1": _row(1, "T03", "2026-12-14T15:00:00+00:00", gv="v0.1")}
    errs = " ".join(w14sa.check_inputs(first, bad, cfg, first_p, fz))
    assert "1/2" in errs and "기준 고정" in errs and "정의서 버전" in errs
    # 첫 라벨을 고치면 무효
    _write(first_p, [_row(1, "T03;T07", "2026-12-14T14:00:00+00:00"), _row(2, "T06", "2026-12-14T14:01:00+00:00")])
    assert any("무효" in e for e in w14sa.check_inputs(w14sa.rows(first_p), ok, cfg, first_p, fz))


def test_score_and_report_render():
    first = {str(i): _row(i, lab, "2026-12-14T14:00:00+00:00")
             for i, lab in enumerate(["T03", "T03;T06", "T07", "T08", "", "T03;T07", "T06", "T08"], 1)}
    relabel = {str(i): _row(i, lab, "2026-12-16T02:00:00+00:00")
               for i, lab in enumerate(["T03", "T03", "T07", "T08", "T07", "T03;T07", "T06", ""], 1)}
    pt = {t: {"f1": 0.5} for t in JT}
    holdout = {"results": {"A 키워드": {"macro_f1": 0.494, "per_type": pt}}}
    cfg = {"judge_types": JT, "n_boot": 200, "seed": 0, "plan": "p.md", "plan_fixed_at": "x",
           "target": 0.75, "unstable": 0.60}
    o = w14sa.score(first, relabel, cfg, holdout, None)
    assert o["n"] == 8 and 0 < o["self_macro_f1"] < 1
    assert o["verdict"]["label"] in {"목표 유지", "목표 재설정", "정의서 정리 먼저"}
    assert o["gap_hours_median"] == 36.0
    md = w14sa.write_report(o)
    assert "판정:" in md and "A 키워드" in md and "T08 스토리·연출" in md
    assert "계획과 다른 점" not in md  # 36시간 간격이면 계획대로


def test_report_notes_early_relabel():
    first = {str(i): _row(i, "T03", "2026-12-14T14:30:00+00:00") for i in range(1, 5)}
    relabel = {str(i): _row(i, "T03", "2026-12-14T23:30:00+00:00") for i in range(1, 5)}
    cfg = {"judge_types": JT, "n_boot": 50, "seed": 0, "plan": "p.md", "plan_fixed_at": "x",
           "target": 0.75, "unstable": 0.60}
    o = w14sa.score(first, relabel, cfg, {"results": {}}, None)
    assert o["gap_hours_median"] == 9.0
    assert "계획과 다른 점" in w14sa.write_report(o)
