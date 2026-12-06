"""14-1단계: 온라인 A/B 실험의 배정·SRM 검사·표본 계산 (docs/ab_test_plan.md 3절).

- 배정 단위는 스튜디오 계정. hash(account_id + 실험 이름) mod 100 이 0–49 면 A, 50–99 면 B (고정 배정).
- SRM(표본 비율 불일치): 배정 건수를 기대 비율과 카이제곱(자유도 1)으로 비교해 p < 0.001 이면 결과를 쓰지 않는다.
- 표본 계산: 두 비율 비교(양측 유의수준 0.05, 검정력 0.8)의 버전당 필요 계정 수.
"""
from __future__ import annotations

import hashlib
import math

EXPERIMENT = "ab-confirmed-view-v1"
SRM_ALPHA = 0.001


def bucket(account_id: str, experiment: str = EXPERIMENT) -> int:
    return int(hashlib.sha256(f"{account_id}{experiment}".encode("utf-8")).hexdigest()[:8], 16) % 100


def assign(account_id: str, experiment: str = EXPERIMENT, split: int = 50) -> str:
    return "A" if bucket(account_id, experiment) < split else "B"


def _norm_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def srm_check(n_a: int, n_b: int, expected_a: float = 0.5) -> dict:
    """카이제곱 적합도(자유도 1). p 값은 표준정규로 계산한다(χ²₁ = Z²)."""
    n = n_a + n_b
    ea, eb = n * expected_a, n * (1 - expected_a)
    chi2 = (n_a - ea) ** 2 / ea + (n_b - eb) ** 2 / eb if n else 0.0
    p = 2 * (1 - _norm_cdf(math.sqrt(chi2)))
    return {"n_a": n_a, "n_b": n_b, "chi2": round(chi2, 4), "p": round(p, 6), "srm": p < SRM_ALPHA}


def sample_size(p1: float, p2: float, z_alpha: float = 1.959964, z_beta: float = 0.841621) -> int:
    """두 비율 비교에서 버전당 필요한 표본 수(양측 0.05, 검정력 0.8)."""
    pbar = (p1 + p2) / 2
    num = z_alpha * math.sqrt(2 * pbar * (1 - pbar)) + z_beta * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    return math.ceil(num ** 2 / (p1 - p2) ** 2)
