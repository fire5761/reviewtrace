"""4단계: 비추천 리뷰 수집·정제, 작성자 정보 제거, T1 묶음 A·B 확정.

- 수집: Steam IUserReviewsService/GetAppReviews (api.steampowered.com), 비추천만, 언어별.
  기존 store.steampowered.com/appreviews 는 2026-10-22에 종료되어 상점 첫 화면으로 돌아간다.
  새 API는 input_json 하나로 받는다: filter 1=최신순, purchase_type 1=전체, review_type 2=비추천
  (logs/diag_reviews2.log 에서 확인).
- 작성자 정보: author 객체(steamid 등)는 받는 즉시 버리고 디스크에 쓰지 않는다 (R08).
  플레이 시간(작성 시점)만 편향 점검(A7)용으로 남긴다.
- 정제: 10자 미만 제외, 리뷰 ID 중복·같은 본문 중복 제거, 언어 불일치 제외 (05 처리 흐름).
- 묶음: 3단계 후보 기간별 영어·한국어 비추천 수를 세고 A2 규칙으로 A·B를 고른다.

원문(data/raw, data/clean)은 저장소에 올리지 않는다 (A8). 저장소에는 data_manifest.json만 올린다.
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import requests

UA = {"User-Agent": "reviewtrace-course-project/0.1"}
REVIEWS_URL = "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"
LANG_CODE = {"english": "en", "koreana": "ko"}
STEAMID_RE = re.compile(r"\b7656119\d{10}\b")

# 리뷰에서 남길 필드 (author 객체는 저장하지 않는다)
KEEP = ("recommendationid", "language", "review", "timestamp_created", "timestamp_updated",
        "voted_up", "votes_up", "steam_purchase", "received_for_free",
        "written_during_early_access", "timestamp_dev_responded", "refunded",
        "primarily_steam_deck")


def _strip(r: dict) -> dict:
    out = {k: r.get(k) for k in KEEP}
    a = r.get("author") or {}
    out["playtime_at_review_min"] = a.get("playtime_at_review")
    out["has_dev_response"] = bool(r.get("developer_response"))
    return out


def _params(appid: int, language: str, cursor: str, num_per_page: int = 100) -> dict:
    body = {"appid": appid, "filter": 1, "purchase_type": 1, "review_type": 2,
            "languages": [language], "num_per_page": num_per_page, "cursor": cursor}
    return {"input_json": json.dumps(body)}


def fetch_negative(appid: int, language: str, sleep: float = 2.0, max_pages: int = 2000,
                   log=print, get=None) -> tuple[list[dict], dict]:
    """비추천 리뷰를 커서로 끝까지 받는다.
    키 없는 호출은 한도가 낮으므로 쪽마다 2초 쉬고, 429·5xx·시간 초과·리디렉션은
    지수 백오프로 재시도한다 (R07). get 은 테스트에서 requests.get 대신 넣는다."""
    get = get or requests.get
    cursor, seen_cursors, rows = "*", set(), []
    stats = {"pages": 0, "retries": 0}
    for _ in range(max_pages):
        for attempt in range(6):
            try:
                resp = get(REVIEWS_URL, params=_params(appid, language, cursor), headers=UA,
                           timeout=30, allow_redirects=False)
                if resp.status_code == 429 or resp.status_code >= 500 or 300 <= resp.status_code < 400:
                    raise requests.HTTPError(f"status {resp.status_code}")
                resp.raise_for_status()
                data = resp.json()["response"]
                break
            except (requests.RequestException, ValueError, KeyError) as e:
                stats["retries"] += 1
                wait = min(120, 2 ** attempt * 5)
                log(f"[retry] {appid} {language} {e} → {wait}s 대기")
                time.sleep(wait)
        else:
            raise RuntimeError(f"{appid} {language}: 재시도 6회 실패")
        batch = data.get("reviews") or []
        stats["pages"] += 1
        rows.extend(_strip(r) for r in batch)
        nxt = data.get("cursor")
        if not batch or not nxt or nxt in seen_cursors:
            break
        seen_cursors.add(nxt)
        cursor = nxt
        if stats["pages"] % 10 == 0:
            log(f"  {appid} {language}: {stats['pages']}쪽, {len(rows)}건")
        time.sleep(sleep)
    return rows, stats


def detect_lang(text: str) -> tuple[str | None, float]:
    try:
        from langdetect import DetectorFactory, detect_langs
        DetectorFactory.seed = 0
        best = detect_langs(text)[0]
        return best.lang, best.prob
    except Exception:
        return None, 0.0


def clean(rows: list[dict], min_chars: int = 10) -> tuple[list[dict], Counter]:
    """정제. 제외 사유별 건수를 함께 돌려준다."""
    excluded = Counter()
    out, seen_id, seen_text = [], set(), set()
    for r in rows:
        if r.get("voted_up"):
            excluded["추천 리뷰(혼입)"] += 1
            continue
        rid = str(r["recommendationid"])
        if rid in seen_id:
            excluded["리뷰 ID 중복"] += 1
            continue
        seen_id.add(rid)
        # 본문에 적힌 SteamID64 형식 숫자는 개인 식별 정보이므로 가린다 (R08)
        text = STEAMID_RE.sub("[STEAMID]", (r.get("review") or "").strip())
        if len(text) < min_chars:
            excluded["10자 미만"] += 1
            continue
        norm = re.sub(r"\s+", " ", text.lower())
        if norm in seen_text:
            excluded["같은 본문 중복"] += 1
            continue
        seen_text.add(norm)
        want = LANG_CODE.get(r.get("language"), None)
        lang, prob = detect_lang(text)
        # 짧은 글은 감지가 불안정하므로 20자 이상·확신 0.9 이상일 때만 불일치로 제외한다
        if want and lang and lang != want and prob >= 0.9 and len(text) >= 20:
            excluded["언어 불일치"] += 1
            continue
        r = dict(r, review=text, lang_detected=lang)
        out.append(r)
    return out, excluded


def _day(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).date().isoformat()


def weekly_counts(rows: list[dict]) -> dict[str, int]:
    """작성 시각 기준 주간 비추천 수 (ISO 주, UTC)."""
    c = Counter()
    for r in rows:
        y, w, _ = datetime.fromtimestamp(r["timestamp_created"], tz=timezone.utc).isocalendar()
        c[f"{y}-W{w:02d}"] += 1
    return dict(sorted(c.items()))


def window_counts(rows: list[dict], windows: list[dict]) -> list[dict]:
    out = []
    for w in windows:
        n = sum(1 for r in rows if w["start"] <= _day(r["timestamp_created"]) <= w["end"])
        out.append({**w, "negatives_en_ko": n})
    return out


def choose_pair(wins: list[dict], min_n: int = 150, max_diff: float = 0.20) -> dict:
    """A2 규칙: 각 150건 이상, 건수 차이 20% 이내 (차이 = |a-b| / max(a,b)).
    조건을 만족하는 쌍이 여럿이면 차이가 가장 작은 쌍, 같으면 더 최근 쌍을 고른다."""
    ok = [w for w in wins if not w.get("excluded") and w["negatives_en_ko"] >= min_n]
    pairs = []
    for a, b in combinations(ok, 2):
        na, nb = a["negatives_en_ko"], b["negatives_en_ko"]
        diff = abs(na - nb) / max(na, nb)
        pairs.append({"A": a["patch_date"], "B": b["patch_date"], "nA": na, "nB": nb,
                      "diff": round(diff, 3), "ok": diff <= max_diff})
    good = sorted([p for p in pairs if p["ok"]], key=lambda p: (p["diff"], -int(p["B"].replace("-", ""))))
    return {"rule": f"각 {min_n}건 이상, 차이 {int(max_diff*100)}% 이내",
            "eligible_windows": [w["patch_date"] for w in ok],
            "pairs": pairs,
            "chosen": good[0] if good else None}


def pii_check(paths: list[Path]) -> list[str]:
    """저장된 파일에 steamid 필드나 SteamID64 형식 숫자가 없는지 검사 (R08)."""
    lines = []
    for p in paths:
        text = p.read_text(encoding="utf-8")
        n_field = text.count('"steamid"') + text.count('"author"')
        n_id = len(STEAMID_RE.findall(text))
        lines.append(f"{p.name}: author/steamid 필드 {n_field}건, SteamID64 형식 숫자 {n_id}건")
    return lines


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run(root: Path, offline: bool = False, log=print) -> dict:
    cfg = json.loads((root / "config" / "games.json").read_text(encoding="utf-8"))
    rule = cfg["t1_window"]
    cands = json.loads((root / "data" / "manifest" / "patch_candidates.json").read_text(encoding="utf-8"))
    raw_dir, clean_dir = root / "data" / "raw", root / "data" / "clean"
    manifest = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "languages": cfg["languages"], "time_basis": "작성 시각(timestamp_created), UTC",
                "games": []}
    saved = []
    for g in cfg["games"]:
        appid = g["appid"]
        rows, fetch_stats = [], {}
        for lang in cfg["languages"]:
            p = raw_dir / f"{appid}_{lang}.jsonl"
            if offline:
                part = read_jsonl(p)
                st = {"pages": None, "retries": None}
            else:
                log(f"[수집] {g['name']} {lang}")
                part, st = fetch_negative(appid, lang, log=log)
                write_jsonl(p, part)
            saved.append(p)
            fetch_stats[lang] = {**st, "collected": len(part)}
            rows.extend(part)
        cleaned, excluded = clean(rows)
        cp = clean_dir / f"{appid}_negative_clean.jsonl"
        write_jsonl(cp, cleaned)
        saved.append(cp)
        gw = next(x for x in cands["games"] if x["appid"] == appid)
        wins = window_counts(cleaned, gw["windows"])
        entry = {
            "role": g["role"], "name": g["name"], "appid": appid,
            "collected": fetch_stats,
            "collected_total": len(rows),
            "excluded": dict(excluded),
            "clean_total": len(cleaned),
            "masked_steamid_reviews": sum(1 for r in cleaned if "[STEAMID]" in r["review"]),
            "clean_by_language": dict(Counter(r["language"] for r in cleaned)),
            "weekly_negative": weekly_counts(cleaned),
            "windows": [{k: w[k] for k in ("patch_date", "start", "end", "days", "excluded", "negatives_en_ko")}
                        for w in wins],
        }
        if g["role"] == "main":
            entry["t1_pair"] = choose_pair(wins, rule["min_negative"], rule["max_diff_ratio"])
        manifest["games"].append(entry)
    out = root / "data" / "manifest" / "data_manifest.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    pii = pii_check(saved)
    (root / "logs" / "pii_check.log").write_text(
        f"검사 시각(UTC): {manifest['created_at']}\n" + "\n".join(pii) + "\n", encoding="utf-8")
    return manifest
