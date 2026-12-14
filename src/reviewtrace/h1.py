"""14단계 H1 판정 규칙 (기획서 06 성공·실패·중단 기준, 부록 E1). 시험셋을 보기 전에 고정했다.

- 성공(유지): LLM macro-F1 ≥ 0.75 이고 ≥ 기준선 B + 0.10
- 유지(미달 폭을 한계로 보고): B + 0.05 ≤ LLM 이지만 성공 기준 미달
- 축소·전환(중단 기준): LLM < B + 0.05 → 유형을 5–6개로 줄이거나 '기준선 + 사람 검토' 구조로 전환
- 판정에 쓰는 정답은 정의서 v0.2 로 확정한 시험셋 라벨(labels/eval_v1_labels.csv)이고,
  기준선 A·B 는 8단계에 고정한 예측을 새 정답으로 다시 채점한 값이다.
- 참고(판정에 쓰지 않음): v0.1 첫 라벨(1851bfb)과 긴 리뷰 재확인 반영본(93df8e4) 기준 점수.
"""
from __future__ import annotations

TARGET = 0.75
SUCCESS_MARGIN = 0.10
STOP_MARGIN = 0.05


def verdict(llm: float, base_b: float) -> dict:
    success = llm >= TARGET and llm >= base_b + SUCCESS_MARGIN
    stop = llm < base_b + STOP_MARGIN
    if success:
        code, text = "success", "H1 성공 → 유지"
    elif stop:
        code, text = "stop", "H1 중단 기준 해당 → 축소·전환(유형 축소 또는 기준선 + 사람 검토)"
    else:
        code, text = "maintain", "H1 성공 기준 미달, 중단 기준 위 → 유지(미달 폭을 한계로 보고)"
    return {"code": code, "text": text, "llm": llm, "base_b": base_b,
            "success_line": round(max(TARGET, base_b + SUCCESS_MARGIN), 4),
            "stop_line": round(base_b + STOP_MARGIN, 4)}


def top3(counts: dict, types: list[str]) -> list[str]:
    ranked = sorted(((t, counts.get(t, 0)) for t in types if counts.get(t, 0) > 0), key=lambda x: (-x[1], x[0]))
    return [t for t, _ in ranked[:3]]


def holdout_v3_verdict(v3: float, kw: float, v1: float, t06_pred: int, t06_gold: int, schema_rate: float) -> dict:
    """14주차 프롬프트 v3 실험 판정 (docs/prompt_v3_plan.md 에 실행 전에 고정)."""
    checks = {
        "v3_minus_keyword_ge_0.05": round(v3 - kw, 4) >= 0.05,
        "v3_minus_v1_ge_0.05": round(v3 - v1, 4) >= 0.05,
        "t06_over_prediction_ok": t06_pred <= (2 * t06_gold if t06_gold else 3),
        "schema_pass_ge_0.99": schema_rate >= 0.99,
    }
    ok = all(checks.values())
    return {"label": "추가 측정(유망)" if ok else "보류 유지", "checks": checks,
            "note": "어느 쪽이든 이번 학기 운영 구조(키워드 잠정 + 사람 검토)는 바꾸지 않는다"}
