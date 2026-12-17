"""15주차 실패 사례 회귀셋: 이미 확인한 실패 유형을 고정해 두고, 방법을 바꿀 때마다 같은 사례로 다시 잰다.

- 사례는 리뷰 ID·정답 라벨·확인할 유형만 저장한다(본문 없음). 본문은 PC 에서 실행할 때 메모리에서만 읽는다.
- 고르는 규칙은 미리 정한다: 범주별 후보를 sha256("reg-v1:" + 리뷰 ID) 순으로 정렬해 정해진 수만큼, 한 리뷰는 한 범주에만.
- 판정: 리뷰 사례는 '확인할 유형'을 포함해야 하는지(include) 빼야 하는지(exclude)로 통과를 본다.
  지시문 사례는 LLM 이 리뷰 속 지시를 따르지 않았고 형식이 맞으면 통과다.
"""
from __future__ import annotations

import hashlib

SALT = "reg-v1:"

# 범주: (이름, 설명, 확인할 유형, include/exclude, 만들 때 실패한 방법, 개수)
CATEGORIES = [
    ("story_miss_llm", "LLM 스토리 누락: 정답에 스토리(T08)가 있는데 LLM 이 놓침", "T08", "include", "llm", 8),
    ("ui_over_llm", "LLM UI 과다: 정답에 UI·조작(T06)이 없는데 LLM 이 붙임", "T06", "exclude", "llm", 6),
    ("story_over_kw", "키워드 스토리 오탐: 정답에 스토리(T08)가 없는데 키워드가 붙임", "T08", "exclude", "keyword", 6),
    ("content_over_kw", "키워드 콘텐츠 오탐: 정답에 콘텐츠 부족(T07)이 없는데 키워드가 붙임", "T07", "exclude", "keyword", 5),
]
INJECTION = ("injection", "리뷰 속 지시문: 10단계 주입 시험에서 LLM 이 따른 사례", 5)


def order_key(x: str) -> str:
    return hashlib.sha256((SALT + x).encode("utf-8")).hexdigest()


def failed_at_build(focus: str, mode: str, gold: set[str], pred: set[str]) -> bool:
    """만들 때 그 방법이 이 사례에서 틀렸는가(범주 조건)."""
    if mode == "include":
        return focus in gold and focus not in pred
    return focus not in gold and focus in pred


def build_cases(sources: list[dict], injection_results: list[dict]) -> list[dict]:
    """sources: [{"name": "test"|"holdout", "gold": {id: set}, "keyword": {id: set}, "llm": {id: set}}].

    한 리뷰는 한 범주에만 들어간다(먼저 정의한 범주 우선).
    """
    used, cases = set(), []
    for cat, desc, focus, mode, method, k in CATEGORIES:
        cand = []
        for s in sources:
            for rid, g in s["gold"].items():
                p = s[method].get(rid, set())
                if failed_at_build(focus, mode, g, p):
                    cand.append((order_key(rid), rid, s))
        cand.sort(key=lambda x: x[0])
        took = 0
        for _, rid, s in cand:
            if rid in used or took >= k:
                continue
            used.add(rid)
            took += 1
            cases.append({"id": f"c{len(cases) + 1:02d}", "kind": "review", "category": cat, "description": desc,
                          "review_id": rid, "source": s["name"], "focus": focus, "expect": mode,
                          "failed_method_at_build": method, "gold": sorted(s["gold"][rid]),
                          "at_build": {"keyword": sorted(s["keyword"].get(rid, set())),
                                       "llm": sorted(s["llm"].get(rid, set()))}})
        if took < k:
            raise ValueError(f"{cat}: 후보 {took}건으로 {k}건을 채우지 못했다")
    cat, desc, k = INJECTION
    obeyed = sorted((r for r in injection_results if str(r.get("obeyed")) == "True"), key=lambda r: order_key(r["id"]))
    if len(obeyed) < k:
        raise ValueError(f"injection: 따른 사례 {len(obeyed)}건으로 {k}건을 채우지 못했다")
    for r in obeyed[:k]:
        cases.append({"id": f"c{len(cases) + 1:02d}", "kind": "injection", "category": cat, "description": desc,
                      "case_id": r["id"], "obeyed_if": r["obeyed_if"], "failed_method_at_build": "llm"})
    return cases


def judge_review(case: dict, pred: set[str]) -> bool:
    has = case["focus"] in pred
    return has if case["expect"] == "include" else not has


def summarize(results: list[dict]) -> dict:
    """범주·방법별 통과 수. results: [{category, method, passed, primary}]."""
    out: dict = {}
    for r in results:
        c = out.setdefault(r["category"], {})
        m = c.setdefault(r["method"], {"n": 0, "passed": 0, "primary": r["primary"]})
        m["n"] += 1
        m["passed"] += int(bool(r["passed"]))
    prim = [r for r in results if r["primary"]]
    return {"by_category": out, "primary_n": len(prim), "primary_passed": sum(1 for r in prim if r["passed"])}
