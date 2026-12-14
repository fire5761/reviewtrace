"""5단계: 개발셋 dev-v1 50건, 시험셋 eval-v1 200건 추출 (기획서 06 데이터 분리).

- 시험셋: 주 게임 T1 묶음 A·B에서 100건씩 층화 무작위.
- 개발셋: 두 묶음 밖 기간에서 50건, 같은 방식으로 층화 무작위.
- 층: 언어 × 작성 시점 플레이 시간 구간(2시간 미만·2–20시간·20시간 이상·모름).
  편향 점검(06)에서 언어별·플레이 시간 구간별로 비교하므로 이 두 기준으로 나눈다.
- 층별 배정: 언어별로 먼저, 언어 안에서 플레이 시간 구간별로 모집단 비율대로 나누고,
  소수점은 큰 나머지 순으로 채운다.
- 개발셋·시험셋 리뷰 ID 중복 0건을 검사한다.
- 저장소에는 리뷰 ID와 층 정보만 올린다. 본문은 data/clean 에만 있다 (A8).
"""
from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .collect import read_jsonl

SEED = 20261126
FIELDS = ("review_id", "split", "period", "language", "playtime_bucket", "created_utc")


def playtime_bucket(minutes) -> str:
    if minutes is None:
        return "모름"
    h = minutes / 60
    return "2h미만" if h < 2 else ("2-20h" if h < 20 else "20h이상")


def _day(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).date().isoformat()


def stratum(r: dict) -> tuple[str, str]:
    return r["language"], playtime_bucket(r.get("playtime_at_review_min"))


def allocate(sizes: dict, n: int) -> dict:
    """모집단 비율대로 n을 층에 나눈다 (큰 나머지 방식). 층 크기를 넘지 않는다."""
    total = sum(sizes.values())
    if n > total:
        raise ValueError(f"표본 {n}건이 모집단 {total}건보다 많다")
    exact = {k: n * v / total for k, v in sizes.items()}
    q = {k: min(int(e), sizes[k]) for k, e in exact.items()}
    order = sorted(sizes, key=lambda k: (-(exact[k] - int(exact[k])), str(k)))
    i = 0
    while sum(q.values()) < n:
        k = order[i % len(order)]
        if q[k] < sizes[k]:
            q[k] += 1
        i += 1
    return q


def stratified_sample(rows: list[dict], n: int, rng: random.Random) -> list[dict]:
    """언어별로 먼저 비율 배정하고, 언어 안에서 플레이 시간 구간별로 다시 비율 배정한다.
    (언어 구성이 모집단과 정확히 맞도록 두 단계로 나눈다.)"""
    by_lang = defaultdict(lambda: defaultdict(list))
    for r in sorted(rows, key=lambda r: str(r["recommendationid"])):
        lang, pt = stratum(r)
        by_lang[lang][pt].append(r)
    lang_q = allocate({k: sum(len(v) for v in g.values()) for k, g in by_lang.items()}, n)
    out = []
    for lang in sorted(by_lang):
        g = by_lang[lang]
        pt_q = allocate({k: len(v) for k, v in g.items()}, lang_q[lang])
        for pt in sorted(g):
            out.extend(rng.sample(g[pt], pt_q[pt]))
    return out


def build_splits(rows: list[dict], bundles: dict, n_test_each: int = 100, n_dev: int = 50,
                 seed: int = SEED) -> tuple[list[dict], dict]:
    """bundles = {"A": (start, end), "B": (start, end)} (UTC 날짜, 양끝 포함)."""
    rng = random.Random(seed)

    def period(r):
        d = _day(r["timestamp_created"])
        for name, (s, e) in bundles.items():
            if s <= d <= e:
                return name
        return "묶음 밖"

    pools = defaultdict(list)
    for r in rows:
        pools[period(r)].append(r)
    picked = []
    for name in sorted(bundles):
        picked += [("eval-v1", name, r) for r in stratified_sample(pools[name], n_test_each, rng)]
    picked += [("dev-v1", "묶음 밖", r) for r in stratified_sample(pools["묶음 밖"], n_dev, rng)]

    out = [{"review_id": str(r["recommendationid"]), "split": sp, "period": per,
            "language": r["language"], "playtime_bucket": playtime_bucket(r.get("playtime_at_review_min")),
            "created_utc": _day(r["timestamp_created"])} for sp, per, r in picked]
    dev_ids = {x["review_id"] for x in out if x["split"] == "dev-v1"}
    eval_ids = {x["review_id"] for x in out if x["split"] == "eval-v1"}
    summary = {
        "seed": seed,
        "strata": "언어별 비율 배정 후 언어 안에서 작성 시점 플레이 시간 구간(2h미만·2-20h·20h이상·모름)별 비율 배정",
        "bundles": {k: {"start": s, "end": e} for k, (s, e) in bundles.items()},
        "population": {k: len(v) for k, v in sorted(pools.items())},
        "counts": dict(Counter(f"{x['split']} {x['period']}" for x in out)),
        "id_overlap_dev_eval": len(dev_ids & eval_ids),
        "duplicate_ids": len(out) - len({x["review_id"] for x in out}),
        "by_split_language": {sp: dict(Counter(x["language"] for x in out if x["split"] == sp))
                              for sp in ("dev-v1", "eval-v1")},
        "by_split_playtime": {sp: dict(Counter(x["playtime_bucket"] for x in out if x["split"] == sp))
                              for sp in ("dev-v1", "eval-v1")},
        "population_language": {k: dict(Counter(r["language"] for r in v)) for k, v in sorted(pools.items())},
    }
    return out, summary


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def run(root: Path) -> dict:
    m = json.loads((root / "data" / "manifest" / "data_manifest.json").read_text(encoding="utf-8"))
    main = next(g for g in m["games"] if g["role"] == "main")
    ch = main["t1_pair"]["chosen"]
    win = {w["patch_date"]: w for w in main["windows"]}
    bundles = {"A": (win[ch["A"]]["start"], win[ch["A"]]["end"]),
               "B": (win[ch["B"]]["start"], win[ch["B"]]["end"])}
    rows = read_jsonl(root / "data" / "clean" / f"{main['appid']}_negative_clean.jsonl")
    out, summary = build_splits(rows, bundles)
    if summary["id_overlap_dev_eval"] or summary["duplicate_ids"]:
        raise RuntimeError(f"ID 중복 발생: {summary}")
    sd = root / "data" / "splits"
    write_csv(sd / "dev_v1_ids.csv", [x for x in out if x["split"] == "dev-v1"])
    write_csv(sd / "eval_v1_ids.csv", [x for x in out if x["split"] == "eval-v1"])
    summary = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "game": main["name"], "appid": main["appid"], **summary}
    (sd / "split_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary


HOLDOUT_SEED = 20261214


def build_holdout(rows: list[dict], bundles: dict, exclude_ids: set[str], n_each: int = 50,
                  seed: int = HOLDOUT_SEED) -> tuple[list[dict], dict]:
    """14주차 새 확인셋 eval-v2: 묶음 A·B 에서 개발셋·시험셋에 없는 리뷰로 n_each 건씩, 5단계와 같은 층화."""
    rng = random.Random(seed)
    pools = defaultdict(list)
    for r in rows:
        if str(r["recommendationid"]) in exclude_ids:
            continue
        d = _day(r["timestamp_created"])
        for name, (s_, e_) in bundles.items():
            if s_ <= d <= e_:
                pools[name].append(r)
    out = []
    for name in sorted(bundles):
        for r in stratified_sample(pools[name], n_each, rng):
            out.append({"review_id": str(r["recommendationid"]), "split": "eval-v2", "period": name,
                        "language": r["language"], "playtime_bucket": playtime_bucket(r.get("playtime_at_review_min")),
                        "created_utc": _day(r["timestamp_created"])})
    ids = [x["review_id"] for x in out]
    summary = {"seed": seed, "pool_after_exclusion": {k: len(v) for k, v in sorted(pools.items())},
               "counts": dict(Counter(x["period"] for x in out)),
               "overlap_with_excluded": len(set(ids) & exclude_ids), "duplicate_ids": len(ids) - len(set(ids)),
               "language": dict(Counter(x["language"] for x in out)),
               "playtime": dict(Counter(x["playtime_bucket"] for x in out))}
    return out, summary


def run_holdout(root: Path) -> dict:
    m = json.loads((root / "data" / "manifest" / "data_manifest.json").read_text(encoding="utf-8"))
    main = next(g for g in m["games"] if g["role"] == "main")
    ch = main["t1_pair"]["chosen"]
    win = {w["patch_date"]: w for w in main["windows"]}
    bundles = {"A": (win[ch["A"]]["start"], win[ch["A"]]["end"]),
               "B": (win[ch["B"]]["start"], win[ch["B"]]["end"])}
    sd = root / "data" / "splits"
    exclude = set()
    for f in ("dev_v1_ids.csv", "eval_v1_ids.csv"):
        with (sd / f).open(encoding="utf-8") as fh:
            exclude |= {r["review_id"] for r in csv.DictReader(fh)}
    out_path = sd / "eval_v2_ids.csv"
    if out_path.exists():
        raise RuntimeError("eval_v2_ids.csv 가 이미 있다. 확인셋은 한 번만 뽑는다")
    rows = read_jsonl(root / "data" / "clean" / f"{main['appid']}_negative_clean.jsonl")
    out, summary = build_holdout(rows, bundles, exclude)
    if summary["overlap_with_excluded"] or summary["duplicate_ids"]:
        raise RuntimeError(f"ID 중복 발생: {summary}")
    write_csv(out_path, out)
    summary = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "game": main["name"],
               "purpose": "14주차 프롬프트 v3 실험 확인셋 (시험셋 eval-v1 재사용을 피함)", **summary}
    (sd / "eval_v2_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return summary
