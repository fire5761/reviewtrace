"""11단계: 개발셋 재라벨 일치도 (기획서 부록 B 11주차, 유형 정의서 규칙 6).

- 유형별 κ: 리뷰마다 '이 유형을 골랐는가'(예/아니오)를 두 번의 라벨로 비교한 Cohen's κ.
- 판정 가능: 두 라벨 중 한 번이라도 그 유형을 5건 이상 고른 유형(평가 지지도 기준과 같은 5건).
  그보다 적으면 κ 값이 몇 건에 크게 흔들리므로 '판정 불가'로 따로 적는다.
- 기준(미리 정함): 판정 가능 유형의 κ가 0.6(가정) 미만이면 정의서를 고치고, 그 유형의 시험셋 라벨을 다시 확인한다.
"""
from __future__ import annotations

import random
from statistics import mean, median

TYPES = [f"T{i:02d}" for i in range(1, 11)]
KAPPA_MIN = 0.6
MIN_SUPPORT = 5


def labels_of(row: dict) -> set[str]:
    return set(row["labels"].split(";")) - {""}


def cohen_kappa(a: list[int], b: list[int]) -> float | None:
    """이진 Cohen's κ. 우연 일치가 1이면(두 번 모두 한쪽 값만) 정의되지 않아 None."""
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    if pe >= 1:
        return None
    return (po - pe) / (1 - pe)


def kappa_ci(a: list[int], b: list[int], n_boot: int = 2000, seed: int = 0) -> tuple[float, float] | None:
    rnd = random.Random(seed)
    idx = list(range(len(a)))
    vals = []
    for _ in range(n_boot):
        s = [rnd.choice(idx) for _ in idx]
        k = cohen_kappa([a[i] for i in s], [b[i] for i in s])
        if k is not None:
            vals.append(k)
    if len(vals) < n_boot * 0.5:
        return None
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def compare(first: dict[str, dict], second: dict[str, dict]) -> dict:
    ids = sorted(set(first) & set(second))
    per = {}
    for t in TYPES:
        a = [int(t in labels_of(first[i])) for i in ids]
        b = [int(t in labels_of(second[i])) for i in ids]
        k = cohen_kappa(a, b)
        judge = max(sum(a), sum(b)) >= MIN_SUPPORT
        ci = kappa_ci(a, b) if judge and k is not None else None
        per[t] = {"first": sum(a), "relabel": sum(b), "both": sum(x and y for x, y in zip(a, b)),
                  "agree_rate": round(sum(x == y for x, y in zip(a, b)) / len(ids), 4) if ids else None,
                  "kappa": None if k is None else round(k, 4), "judgeable": judge,
                  "ci95": [round(x, 4) for x in ci] if ci else None,
                  "below_threshold": bool(judge and k is not None and k < KAPPA_MIN)}
    flat_a = [int(t in labels_of(first[i])) for i in ids for t in TYPES]
    flat_b = [int(t in labels_of(second[i])) for i in ids for t in TYPES]
    exact = [labels_of(first[i]) == labels_of(second[i]) for i in ids]
    jac = []
    for i in ids:
        x, y = labels_of(first[i]), labels_of(second[i])
        jac.append(len(x & y) / len(x | y) if x | y else 1.0)
    note_pairs = [(first[i]["other_note"], second[i]["other_note"]) for i in ids
                  if "T10" in labels_of(first[i]) and "T10" in labels_of(second[i])]
    disagree = [{"review_id": i, "first": ";".join(sorted(labels_of(first[i]))) or "-",
                 "relabel": ";".join(sorted(labels_of(second[i]))) or "-",
                 "uncertain_first": first[i].get("uncertain") == "1",
                 "uncertain_relabel": second[i].get("uncertain") == "1"}
                for i, e in zip(ids, exact) if not e]
    unc = [i for i in ids if first[i].get("uncertain") == "1" or second[i].get("uncertain") == "1"]
    return {"n": len(ids), "missing_in_relabel": sorted(set(first) - set(second)),
            "per_type": per,
            "pooled_kappa": None if cohen_kappa(flat_a, flat_b) is None else round(cohen_kappa(flat_a, flat_b), 4),
            "exact_match": round(mean(exact), 4) if ids else None,
            "mean_jaccard": round(mean(jac), 4) if ids else None,
            "other_note_agree": f"{sum(x == y for x, y in note_pairs)}/{len(note_pairs)}",
            "uncertain_reviews": len(unc),
            "uncertain_disagree": sum(1 for d in disagree if d["uncertain_first"] or d["uncertain_relabel"]),
            "disagreements": disagree,
            "below_threshold_types": [t for t, v in per.items() if v["below_threshold"]],
            "not_judgeable_types": [t for t, v in per.items() if not v["judgeable"]]}


def timing(first: dict[str, dict], second: dict[str, dict]) -> dict:
    ids = sorted(set(first) & set(second))
    f = [float(first[i]["seconds"]) for i in ids]
    s = [float(second[i]["seconds"]) for i in ids]
    return {"first_mean": round(mean(f), 1), "first_median": round(median(f), 1), "first_total": round(sum(f)),
            "relabel_mean": round(mean(s), 1), "relabel_median": round(median(s), 1), "relabel_total": round(sum(s))}


# 14주차: 사람 자기 일치도로 계획서 목표(0.75)가 이 라벨로 도달 가능한 수준인지 본다.
# 기준은 재라벨 전에 docs/self_agreement_v2_plan.md 와 config/self_agreement_v2.json 에 고정했다.
CEILING_TARGET = 0.75
CEILING_UNSTABLE = 0.60


def ceiling_verdict(s: float, target: float = CEILING_TARGET, unstable: float = CEILING_UNSTABLE) -> dict:
    """사람 자기 일치 macro-F1(s)로 목표 0.75의 현실성을 판정한다.

    짧은 간격의 같은 사람 일치도는 기억 효과로 높게 나오는 상한이다. 그래서 s 가 목표 이상이어도
    '도달 가능'이라고 하지 않고 '목표를 낮출 근거가 없다'고만 읽는다. 반대로 상한조차 목표보다 낮으면
    목표가 라벨보다 높게 잡혔다는 근거가 된다.
    """
    if s >= target:
        return {"label": "목표 유지",
                "meaning": "상한으로 읽는 값이 목표 이상이라 목표를 낮출 근거가 없다. 남은 차이는 분류 방법 쪽 과제로 본다"}
    if s >= unstable:
        return {"label": "목표 재설정",
                "meaning": "상한으로 읽는 사람 자기 일치도조차 목표보다 낮다. 다음 버전 성공 기준을 사람 자기 일치도로 다시 잡는다"}
    return {"label": "정의서 정리 먼저",
            "meaning": "라벨 경계가 불안정하다. 다음 버전은 모델 개선보다 정의서·유형 정리를 먼저 하고, 성공 기준은 사람 자기 일치도로 잡는다"}


def unstable_types(per_type_f1: dict[str, float], thr: float = CEILING_UNSTABLE) -> list[str]:
    """자기 일치 F1 이 기준 미만인 유형(경계 불안정 유형)."""
    return [t for t, f in per_type_f1.items() if f < thr]
