"""10단계: 주 게임 배치 공통 로직 (실행은 scripts/step10_batch.py).

- 배치 순서: 묶음 A → 묶음 B → 묶음 밖(작성 시각 순). 중간에 멈춰도 T1 에 필요한 묶음부터 끝난다.
- trace.jsonl 에 한 건씩 바로 덧붙인다. 다시 시작하면 이미 기록된 리뷰는 건너뛴다(리뷰 ID 기준).
  분류실패는 --retry-failed 로 리뷰 ID 기준 다시 분류한다(A7). 리뷰 ID 마다 마지막 기록이 최종이다.
- 집계 두 가지(A7): 확정 기준 = auto_confirmed(사람 검토 전이므로), 전체 포함 = 형식 통과한 모든 예측.
- 표본 부족 기준 비교(A7): 확정 기준 집계에서 10·30·50건별 순위 대상 유형과 상위 3을 비교한다.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .collect import read_jsonl

TYPES9 = [f"T{i:02d}" for i in range(1, 10)]
PERIOD_ORDER = {"A": 0, "B": 1, "묶음 밖": 2}
MIN_SAMPLES = (10, 30, 50)


def day(ts: int) -> str:
    return datetime.fromtimestamp(int(ts), timezone.utc).strftime("%Y-%m-%d")


def load_bundles(root: Path) -> dict:
    s = json.loads((root / "data" / "splits" / "split_summary.json").read_text(encoding="utf-8"))
    return {k: (v["start"], v["end"]) for k, v in s["bundles"].items()}


def period_of(d: str, bundles: dict) -> str:
    for name, (s, e) in bundles.items():
        if s <= d <= e:
            return name
    return "묶음 밖"


def load_batch_items(root: Path) -> tuple[list[dict], dict]:
    """주 게임 정제본 전체를 배치 순서로. 본문은 메모리에서만 쓰고 기록에는 넣지 않는다."""
    m = json.loads((root / "data" / "manifest" / "data_manifest.json").read_text(encoding="utf-8"))
    main = next(g for g in m["games"] if g["role"] == "main")
    bundles = load_bundles(root)
    rows = read_jsonl(root / "data" / "clean" / f"{main['appid']}_negative_clean.jsonl")
    items = [{"review_id": str(r["recommendationid"]), "review": r["review"], "language": r["language"],
              "created": int(r["timestamp_created"]), "day": day(r["timestamp_created"]),
              "period": period_of(day(r["timestamp_created"]), bundles)} for r in rows]
    items.sort(key=lambda x: (PERIOD_ORDER[x["period"]], x["created"], x["review_id"]))
    return items, {"game": main["name"], "appid": main["appid"], "bundles": bundles}


def langfuse_sampled(review_id: str, rate: float) -> bool:
    """리뷰 ID 해시로 고정 표본을 고른다(다시 시작해도 같은 리뷰가 뽑힌다)."""
    if rate >= 1:
        return True
    h = int(hashlib.sha256(review_id.encode()).hexdigest()[:8], 16)
    return (h % 10000) < rate * 10000


def read_trace(path: Path) -> dict[str, dict]:
    """리뷰 ID → 마지막 기록. 마지막 줄이 쓰다 끊겼으면 건너뛴다."""
    out = {}
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            out[r["review_id"]] = r
    return out


def append_trace(f, rec: dict) -> None:
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    f.flush()


def todo(items: list[dict], done: dict, retry_failed: bool) -> list[dict]:
    return [x for x in items if x["review_id"] not in done
            or (retry_failed and done[x["review_id"]]["status"] == "failed")]


def type_counts(recs: list[dict], confirmed_only: bool) -> Counter:
    c = Counter()
    for r in recs:
        if not r["schema_ok"]:
            continue
        if confirmed_only and r["status"] != "auto_confirmed":
            continue
        c.update(r["labels"])
    return c


def ranking(counts: Counter, min_n: int) -> dict:
    """n ≥ min_n 인 T01–T09 만 순위에 올린다. 기타(T10)는 따로 보고한다(A7)."""
    ranked = sorted(((t, counts.get(t, 0)) for t in TYPES9 if counts.get(t, 0) >= min_n),
                    key=lambda x: (-x[1], x[0]))
    tie_3_4 = len(ranked) >= 4 and ranked[2][1] == ranked[3][1]
    return {"min_n": min_n, "ranked": ranked, "top3": [t for t, _ in ranked[:3]],
            "n_ranked": len(ranked), "tie_3_4": tie_3_4,
            "insufficient": sorted(t for t in TYPES9 if 0 < counts.get(t, 0) < min_n),
            "other_T10": counts.get("T10", 0)}


def min_sample_compare(recs_by_period: dict[str, list[dict]]) -> dict:
    out = {}
    for p, recs in recs_by_period.items():
        conf, allc = type_counts(recs, True), type_counts(recs, False)
        out[p] = {"n_reviews": len(recs),
                  "n_confirmed": sum(1 for r in recs if r["status"] == "auto_confirmed"),
                  "confirmed_counts": dict(sorted(conf.items())), "all_counts": dict(sorted(allc.items())),
                  "by_min_n": {str(k): ranking(conf, k) for k in MIN_SAMPLES},
                  "all_inclusive_by_min_n": {str(k): ranking(allc, k) for k in MIN_SAMPLES}}
    return out


def status_summary(recs: list[dict]) -> dict:
    n = len(recs)
    st = Counter(r["status"] for r in recs)
    ok = [r for r in recs if r["schema_ok"]]
    reasons = Counter()
    for r in ok:
        if r["status"] == "pending_review":
            if r["confidence"] < r["threshold"]:
                reasons["low_confidence"] += 1
            if r["sarcasm_suspected"]:
                reasons["sarcasm_suspected"] += 1
            if not r["evidence_ok"]:
                reasons["evidence_not_verbatim"] += 1
    return {"n": n, "status": dict(st), "schema_pass_rate": round(len(ok) / n, 4) if n else None,
            "review_queue_ratio": round(st.get("pending_review", 0) / n, 4) if n else None,
            "evidence_verbatim_rate": round(sum(r["evidence_ok"] for r in ok) / len(ok), 4) if ok else None,
            "pending_reasons": dict(reasons),
            "error_codes": dict(Counter(r["error_code"] for r in recs if r["error_code"])),
            "provider_retries": sum(r["provider_retries"] for r in recs),
            "truncated_input": sum(r["truncated"] for r in recs),
            "input_tokens": sum(r["input_tokens"] for r in recs),
            "output_tokens": sum(r["output_tokens"] for r in recs),
            "latency_ms_sum": round(sum(r["latency_ms"] for r in recs), 1)}


def gpu_energy_wh(samples: list[tuple[float, float]]) -> float | None:
    """(시각 초, 와트) 표본을 사다리꼴로 적분한 Wh."""
    if len(samples) < 2:
        return None
    wh = 0.0
    for (t0, w0), (t1, w1) in zip(samples, samples[1:]):
        if 0 < t1 - t0 < 600:  # 10분 넘는 공백(멈춤·재시작)은 넣지 않는다
            wh += (w0 + w1) / 2 * (t1 - t0) / 3600
    return round(wh, 2)


def cost_table(n_done: int, n_valid: int, wall_s: float, tokens_in: int, tokens_out: int,
               gpu_wh: float | None, prices: dict) -> dict:
    """1천 건당·유효 결과 1건당 비용. 로컬이라 API 청구는 0원이고, 시간·전력과 가상 API 단가로 본다."""
    k = 1000 / n_done if n_done else 0
    api_std = (tokens_in * prices["haiku_in_usd_per_m"] + tokens_out * prices["haiku_out_usd_per_m"]) / 1e6
    out = {"n_done": n_done, "n_valid": n_valid, "wall_hours": round(wall_s / 3600, 3),
           "per_1k": {"hours": round(wall_s / 3600 * k, 3), "input_tokens": round(tokens_in * k),
                      "output_tokens": round(tokens_out * k),
                      "api_usd_actual": 0.0,
                      "hypothetical_haiku_usd": round(api_std * k, 4),
                      "hypothetical_haiku_batch_usd": round(api_std * k * prices["batch_discount"], 4)},
           "throughput_per_hour": round(n_done / (wall_s / 3600), 1) if wall_s else None}
    if gpu_wh is not None:
        kwh_1k = gpu_wh / 1000 * k
        out["per_1k"]["gpu_kwh"] = round(kwh_1k, 4)
        out["per_1k"]["gpu_electricity_krw"] = round(kwh_1k * prices["krw_per_kwh"], 1)
    if n_valid:
        out["per_valid_result_krw_haiku"] = round(api_std / n_valid * prices["usd_krw"], 4)
    return out


def peak_days(items: list[dict]) -> dict:
    by_day = Counter(x["day"] for x in items)
    months = Counter(x["day"][:7] for x in items)
    top = by_day.most_common(5)
    return {"peak_day": top[0] if top else None, "top5_days": top,
            "by_month": dict(sorted(months.items()))}


def write_pred(path: Path, items: list[dict], recs: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["review_id", "period", "day", "language", "labels", "other_note", "status", "confidence",
                    "sarcasm_suspected", "evidence_ok", "schema_ok", "error_code"])
        for x in items:
            r = recs.get(x["review_id"])
            if r is None:
                continue
            w.writerow([x["review_id"], x["period"], x["day"], x["language"], ";".join(r["labels"]),
                        r["other_note"], r["status"], r["confidence"], int(r["sarcasm_suspected"]),
                        int(r["evidence_ok"]), int(r["schema_ok"]), r["error_code"] or ""])
