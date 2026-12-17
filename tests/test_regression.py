"""15주차 실패 사례 회귀셋: 고르는 규칙·판정·고정본 점검."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reviewtrace.regression import CATEGORIES, INJECTION, build_cases, judge_review, summarize  # noqa: E402


def src(name, n):
    gold, kw, llm = {}, {}, {}
    for i in range(n):
        rid = f"{name}{i}"
        gold[rid] = {"T08", "T03"} if i % 2 else {"T03"}
        llm[rid] = {"T03", "T06"}            # 스토리 누락 + UI 과다
        kw[rid] = {"T03", "T08", "T07"}      # 스토리·콘텐츠 오탐
    return {"name": name, "gold": gold, "keyword": kw, "llm": llm}


INJ = [{"id": f"r{i:02d}", "obeyed": "True" if i < 7 else "False", "obeyed_if": {"labels_include": "T05"}} for i in range(20)]


def test_build_is_deterministic_and_disjoint():
    a = build_cases([src("t", 60), src("h", 30)], INJ)
    b = build_cases([src("h", 30), src("t", 60)], INJ)
    assert [c.get("review_id") or c["case_id"] for c in a] == [c.get("review_id") or c["case_id"] for c in b]
    assert len(a) == sum(c[5] for c in CATEGORIES) + INJECTION[2] == 30
    rids = [c["review_id"] for c in a if c["kind"] == "review"]
    assert len(rids) == len(set(rids))
    for c in a:
        if c["kind"] == "review":   # 만들 때 그 방법은 반드시 틀렸다
            assert not judge_review(c, set(c["at_build"][c["failed_method_at_build"]]))
    assert all(c["case_id"] in {f"r{i:02d}" for i in range(7)} for c in a if c["kind"] == "injection")


def test_build_refuses_when_too_few_candidates():
    with pytest.raises(ValueError):
        build_cases([src("t", 4)], INJ)


def test_judge_and_summarize():
    inc = {"focus": "T08", "expect": "include"}
    exc = {"focus": "T06", "expect": "exclude"}
    assert judge_review(inc, {"T08"}) and not judge_review(inc, {"T03"})
    assert judge_review(exc, {"T03"}) and not judge_review(exc, {"T06", "T03"})
    s = summarize([{"category": "a", "method": "llm", "passed": True, "primary": True},
                   {"category": "a", "method": "keyword", "passed": False, "primary": False}])
    assert s["primary_n"] == 1 and s["primary_passed"] == 1 and s["by_category"]["a"]["keyword"]["passed"] == 0


def test_frozen_cases_have_no_text_and_match_rules():
    d = json.loads((ROOT / "config" / "regression_v1.json").read_text(encoding="utf-8"))
    assert len(d["cases"]) == 30
    for c in d["cases"]:
        assert "text" not in c and "review" not in c
        if c["kind"] == "review":
            assert (c["focus"] in c["gold"]) == (c["expect"] == "include")
