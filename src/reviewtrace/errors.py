"""14주차-2 오류 분해: macro-F1 을 어디서 얼마나 잃었는지 라벨과 예측만으로 나눈다(본문은 쓰지 않는다).

- 유형 t 의 F1 손실은 1 - F1 = (FP + FN) / (2TP + FP + FN) 이므로 오탐 몫과 누락 몫으로 정확히 나뉜다.
  macro-F1 은 판정 유형 k 개의 단순 평균이라, 유형마다 (1 - F1) / k 만큼 macro 에서 빠진다.
  그래서 모든 유형의 손실을 더하면 1 - macro-F1 과 같다.
- 오탐(FP)은 정답이 빈 리뷰에서 나왔는지, 다른 유형이 있는 리뷰에 덧붙였는지로 나눈다.
- 누락(FN)은 그 리뷰에 아무 유형도 고르지 않았는지, 다른 유형만 골랐는지로 나눈다.
- 이미 한 번 쓴 시험셋·확인셋에서 하는 기술(記述) 분석이다. 여기서 방법이나 기준을 고르지 않는다.
"""
from __future__ import annotations

from collections import Counter

OVER, UNDER = 1.5, 1 / 1.5  # 예측 수 / 정답 수 가 이 범위를 벗어나면 과다·누락 쪽으로 본다


def direction(predicted: int, support: int) -> str:
    if support == 0:
        return "정답 없음"
    r = predicted / support
    if r >= OVER:
        return "과다 예측"
    if r <= UNDER:
        return "누락"
    return "수는 비슷(혼동)"


def _counts(gold: dict, pred: dict, ids: list[str], t: str) -> tuple[int, int, int]:
    tp = sum(1 for i in ids if t in gold[i] and t in pred.get(i, set()))
    fp = sum(1 for i in ids if t not in gold[i] and t in pred.get(i, set()))
    fn = sum(1 for i in ids if t in gold[i] and t not in pred.get(i, set()))
    return tp, fp, fn


def _f1(tp: int, fp: int, fn: int) -> float:
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def loss_breakdown(gold: dict, pred: dict, ids: list[str], jt: list[str]) -> dict:
    k = len(jt)
    out = {}
    for t in jt:
        tp, fp, fn = _counts(gold, pred, ids, t)
        den = 2 * tp + fp + fn
        out[t] = {"tp": tp, "fp": fp, "fn": fn, "support": tp + fn, "predicted": tp + fp,
                  "f1": round(_f1(tp, fp, fn), 4),
                  "loss": round((fp + fn) / den / k, 4) if den else 0.0,
                  "loss_fp": round(fp / den / k, 4) if den else 0.0,
                  "loss_fn": round(fn / den / k, 4) if den else 0.0,
                  "direction": direction(tp + fp, tp + fn)}
    return out


def fp_sources(gold: dict, pred: dict, ids: list[str], t: str, jt: list[str]) -> dict:
    """유형 t 오탐이 난 리뷰: 정답이 빈 리뷰 / 다른 유형이 있는 리뷰(그 정답 유형 분포)."""
    fp_ids = [i for i in ids if t not in gold[i] and t in pred.get(i, set())]
    empty = [i for i in fp_ids if not gold[i]]
    co = Counter(g for i in fp_ids if gold[i] for g in gold[i])
    return {"fp": len(fp_ids), "gold_empty": len(empty), "gold_other": len(fp_ids) - len(empty),
            "gold_types_of_other": dict(co.most_common())}


def fn_sinks(gold: dict, pred: dict, ids: list[str], t: str, jt: list[str]) -> dict:
    """유형 t 를 놓친 리뷰: 아무 유형도 고르지 않음 / 다른 유형만 고름(고른 유형 분포)."""
    fn_ids = [i for i in ids if t in gold[i] and t not in pred.get(i, set())]
    none = [i for i in fn_ids if not pred.get(i, set())]
    inst = Counter(p for i in fn_ids for p in pred.get(i, set()))
    return {"fn": len(fn_ids), "pred_empty": len(none), "pred_other": len(fn_ids) - len(none),
            "pred_types_instead": dict(inst.most_common())}


def one_review_effect(gold: dict, pred: dict, ids: list[str], jt: list[str]) -> dict:
    """리뷰 한 건을 더 맞히면(누락 1건 → 정답) macro-F1 이 얼마나 오르나. 작은 유형일수록 크다."""
    k = len(jt)
    out = {}
    for t in jt:
        tp, fp, fn = _counts(gold, pred, ids, t)
        if fn:
            out[t] = round((_f1(tp + 1, fp, fn - 1) - _f1(tp, fp, fn)) / k, 4)
        elif fp:
            out[t] = round((_f1(tp, fp - 1, fn) - _f1(tp, fp, fn)) / k, 4)
        else:
            out[t] = 0.0
    return out


def cardinality(gold: dict, pred: dict, ids: list[str], jt: list[str]) -> dict:
    """리뷰당 판정 유형 라벨 수(평균)와 빈 라벨 비율."""
    js = set(jt)
    g = [len(gold[i] & js) for i in ids]
    p = [len(pred.get(i, set()) & js) for i in ids]
    n = len(ids)
    return {"gold_mean": round(sum(g) / n, 3), "pred_mean": round(sum(p) / n, 3),
            "gold_empty_rate": round(sum(1 for x in g if x == 0) / n, 3),
            "pred_empty_rate": round(sum(1 for x in p if x == 0) / n, 3)}


def breakdown(gold: dict, pred: dict, ids: list[str], jt: list[str]) -> dict:
    lb = loss_breakdown(gold, pred, ids, jt)
    macro = round(sum(v["f1"] for v in lb.values()) / len(jt), 4)
    return {"macro_f1": macro, "total_loss": round(1 - macro, 4),
            "loss_fp": round(sum(v["loss_fp"] for v in lb.values()), 4),
            "loss_fn": round(sum(v["loss_fn"] for v in lb.values()), 4),
            "per_type": lb,
            "fp_sources": {t: fp_sources(gold, pred, ids, t, jt) for t in jt},
            "fn_sinks": {t: fn_sinks(gold, pred, ids, t, jt) for t in jt},
            "one_review_effect": one_review_effect(gold, pred, ids, jt),
            "cardinality": cardinality(gold, pred, ids, jt)}
