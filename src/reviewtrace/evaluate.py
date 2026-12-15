"""평가 공통 (8단계 기준선, 14단계 H1 판정에 같이 쓴다). 기획서 A7 평가 분모를 따른다.

- 유형별 이진 판정: 시험셋 전체(200건)를 분모로 T01–T09 유형마다 precision·recall·F1.
- 기타(T10)는 macro 평균에서 빼고 따로 보고한다.
- 지지도(정답에 그 유형이 있는 리뷰 수) 5건 미만 유형은 '판정 불가'로 표시한다.
  주 지표 macro-F1 은 판정 가능 유형만 단순 평균하고, 참고로 9개 전체 평균도 함께 낸다.
- 두 방법의 차이는 같은 리뷰 집합의 부트스트랩 95% 구간으로 보고한다.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

TYPES9 = [f"T{i:02d}" for i in range(1, 10)]
MIN_SUPPORT = 5


def load_labels(path: Path) -> dict[str, set[str]]:
    with path.open(encoding="utf-8") as f:
        return {r["review_id"]: set(r["labels"].split(";")) - {""} for r in csv.DictReader(f)}


def _f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def per_type(gold: dict, pred: dict, ids: list[str], types=TYPES9 + ["T10"]) -> dict:
    out = {}
    for t in types:
        tp = sum(1 for i in ids if t in gold[i] and t in pred.get(i, set()))
        fp = sum(1 for i in ids if t not in gold[i] and t in pred.get(i, set()))
        fn = sum(1 for i in ids if t in gold[i] and t not in pred.get(i, set()))
        p, r, f = _f1(tp, fp, fn)
        out[t] = {"support": tp + fn, "predicted": tp + fp, "tp": tp, "fp": fp, "fn": fn,
                  "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}
    return out


def judgeable(gold: dict, ids: list[str], min_support: int = MIN_SUPPORT) -> list[str]:
    return [t for t in TYPES9 if sum(1 for i in ids if t in gold[i]) >= min_support]


def macro(pt: dict, types: list[str]) -> float:
    return round(sum(pt[t]["f1"] for t in types) / len(types), 4) if types else 0.0


def evaluate(gold: dict, pred: dict, ids: list[str], judge_types: list[str] | None = None) -> dict:
    pt = per_type(gold, pred, ids)
    jt = judge_types if judge_types is not None else judgeable(gold, ids)
    return {"n": len(ids), "judgeable_types": jt,
            "not_judgeable": [t for t in TYPES9 if t not in jt],
            "macro_f1": macro(pt, jt), "macro_f1_all9": macro(pt, TYPES9),
            "exact_match": round(sum(1 for i in ids if gold[i] == pred.get(i, set())) / len(ids), 4),
            "per_type": pt}


def bootstrap_diff(gold: dict, pred_a: dict, pred_b: dict, ids: list[str], judge_types: list[str],
                   n: int = 2000, seed: int = 0) -> dict:
    """macro-F1(a) - macro-F1(b) 의 부트스트랩 95% 구간. 판정 가능 유형은 전체 시험셋 기준으로 고정한다."""
    rng = random.Random(seed)
    diffs = []
    for _ in range(n):
        s = [rng.choice(ids) for _ in ids]
        # 같은 리뷰가 여러 번 뽑히므로 위치 키로 바꿔 센다
        g = {k: gold[i] for k, i in enumerate(s)}
        a = {k: pred_a.get(i, set()) for k, i in enumerate(s)}
        b = {k: pred_b.get(i, set()) for k, i in enumerate(s)}
        keys = list(g)
        diffs.append(macro(per_type(g, a, keys, judge_types), judge_types)
                     - macro(per_type(g, b, keys, judge_types), judge_types))
    diffs.sort()
    point = (macro(per_type(gold, pred_a, ids, judge_types), judge_types)
             - macro(per_type(gold, pred_b, ids, judge_types), judge_types))
    return {"diff": round(point, 4), "ci95": [round(diffs[int(0.025 * n)], 4), round(diffs[int(0.975 * n) - 1], 4)],
            "n_boot": n, "seed": seed}


def bootstrap_macro(gold: dict, pred: dict, ids: list[str], judge_types: list[str],
                    n: int = 2000, seed: int = 0) -> dict:
    """macro-F1 한 값의 부트스트랩 95% 구간(14주차 사람 자기 일치도). 유형은 고정해 둔 판정 유형을 쓴다."""
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        s = [rng.choice(ids) for _ in ids]
        g = {k: gold[i] for k, i in enumerate(s)}
        p = {k: pred.get(i, set()) for k, i in enumerate(s)}
        vals.append(macro(per_type(g, p, list(g), judge_types), judge_types))
    vals.sort()
    return {"macro_f1": macro(per_type(gold, pred, ids, judge_types), judge_types),
            "ci95": [round(vals[int(0.025 * n)], 4), round(vals[int(0.975 * n) - 1], 4)], "n_boot": n, "seed": seed}
