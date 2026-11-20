"""3단계: 패치 날짜 확인과 T1 묶음 후보 계산.

- Steam 뉴스(GetNewsForApp)에서 패치·업데이트 공지를 찾는다.
- 상점 리뷰 히스토그램으로 기간별 비추천 수를 대략 확인한다(전체 언어, 참고용).
- 기획서 A2 규칙으로 묶음 후보를 만든다:
  패치 후 30일, 다음 패치가 나오면 그 전날까지, 출시 직후 30일 제외.
  영어·한국어 비추천 150건 이상·두 묶음 차이 20% 이내 판정은 4단계 수집 후 한다.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests

UA = {"User-Agent": "reviewtrace-course-project/0.1"}
NEWS_URL = "https://api.steampowered.com/ISteamNews/GetNewsForApp/v2/"
APPDETAILS_URL = "https://store.steampowered.com/api/appdetails"
HISTOGRAM_URL = "https://store.steampowered.com/appreviewhistogram/{appid}"

PATCH_RE = re.compile(
    r"(patch|hot ?fix|update|version|\bv\d|\b\d+\.\d+(\.\d+)*\b|패치|업데이트)", re.I
)


def _get(url: str, params: dict | None = None) -> dict:
    r = requests.get(url, params=params, headers=UA, timeout=30)
    r.raise_for_status()
    return r.json()


def fetch_news(appid: int, count: int = 300) -> list[dict]:
    data = _get(NEWS_URL, {"appid": appid, "count": count, "maxlength": 300,
                           "feeds": "steam_community_announcements", "format": "json"})
    items = data.get("appnews", {}).get("newsitems", [])
    out = []
    for it in items:
        out.append({
            "gid": it.get("gid"),
            "date": datetime.fromtimestamp(it["date"], tz=timezone.utc).date().isoformat(),
            "title": it.get("title", ""),
            "tags": it.get("tags", []),
            "url": it.get("url", ""),
        })
    return sorted(out, key=lambda x: x["date"])


def fetch_release_date(appid: int) -> str | None:
    data = _get(APPDETAILS_URL, {"appids": appid, "l": "english", "cc": "us"})
    d = data.get(str(appid), {}).get("data", {}).get("release_date", {}).get("date")
    if not d:
        return None
    for fmt in ("%d %b, %Y", "%b %d, %Y", "%d %B, %Y", "%B %d, %Y"):
        try:
            return datetime.strptime(d, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def fetch_histogram(appid: int) -> dict:
    data = _get(HISTOGRAM_URL.format(appid=appid), {"l": "english", "review_score_preference": 0})
    res = data.get("results", {})
    rollups = [{
        "date": datetime.fromtimestamp(x["date"], tz=timezone.utc).date().isoformat(),
        "up": x.get("recommendations_up", 0),
        "down": x.get("recommendations_down", 0),
    } for x in res.get("rollups", [])]
    recent = [{
        "date": datetime.fromtimestamp(x["date"], tz=timezone.utc).date().isoformat(),
        "up": x.get("recommendations_up", 0),
        "down": x.get("recommendations_down", 0),
    } for x in res.get("recent", [])]
    return {"rollup_type": res.get("rollup_type"), "rollups": rollups, "recent": recent}


# 예고·테스트 브랜치·이벤트 공지는 실제 배포가 아니므로 패치로 보지 않는다
NOT_PATCH_RE = re.compile(r"(sneak peek|coming|test branch|teaser|roadmap|sale|bundle|thank you|win a|community update)", re.I)


def is_patch(item: dict) -> bool:
    title = item.get("title", "")
    if NOT_PATCH_RE.search(title):
        return False
    return "patchnotes" in [t.lower() for t in item.get("tags", [])] or bool(PATCH_RE.search(title))


@dataclass
class Window:
    patch_date: str
    title: str
    start: str
    end: str
    days: int
    cut_by_next_patch: bool
    excluded: str            # 빈 문자열이면 후보
    hist_down_est: int | None  # 히스토그램 기준 비추천 추정(전체 언어, 참고)


def _hist_down(hist: dict, start: date, end: date) -> int | None:
    """기간 [start, end]의 비추천 수 추정. 롤업이 주·월 단위면 겹치는 일수 비율로 나눈다."""
    rows = hist.get("rollups") or []
    if not rows:
        return None
    step = {"week": 7, "month": 30}.get(hist.get("rollup_type") or "", 1)
    total = 0.0
    for r in rows:
        r0 = date.fromisoformat(r["date"])
        r1 = r0 + timedelta(days=step - 1)
        lo, hi = max(r0, start), min(r1, end)
        if lo <= hi:
            total += r["down"] * ((hi - lo).days + 1) / step
    return round(total)


def build_windows(news: list[dict], release: str | None, hist: dict | None,
                  days: int = 30, exclude_first_days: int = 30,
                  today: date | None = None) -> list[Window]:
    today = today or date.today()
    patches = [n for n in news if is_patch(n)]
    # 같은 날 공지가 여러 개면 하나로 본다
    seen, uniq = set(), []
    for p in patches:
        if p["date"] not in seen:
            seen.add(p["date"]); uniq.append(p)
    rel = date.fromisoformat(release) if release else None
    out = []
    for i, p in enumerate(uniq):
        d0 = date.fromisoformat(p["date"])
        end = d0 + timedelta(days=days - 1)
        cut = False
        if i + 1 < len(uniq):
            nxt = date.fromisoformat(uniq[i + 1]["date"])
            if nxt <= end:
                end, cut = nxt - timedelta(days=1), True
        excluded = ""
        if rel and d0 < rel + timedelta(days=exclude_first_days):
            excluded = "출시 직후 30일"
        elif end >= today:
            excluded = "기간이 아직 안 끝남"
        out.append(Window(p["date"], p["title"], d0.isoformat(), end.isoformat(),
                          (end - d0).days + 1, cut, excluded,
                          _hist_down(hist, d0, end) if hist else None))
    return out


def run(config_path: Path, out_dir: Path, offline: bool = False) -> dict:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    rule = cfg["t1_window"]
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "games": []}
    for g in cfg["games"]:
        appid = g["appid"]
        if offline:  # 이미 받은 파일로 다시 계산 (규칙만 바꿨을 때)
            news = json.loads((out_dir / f"patch_news_{appid}.json").read_text(encoding="utf-8"))
            hp = out_dir / f"review_histogram_{appid}.json"
            hist = json.loads(hp.read_text(encoding="utf-8")) if hp.exists() else None
            prev = json.loads((out_dir / "patch_candidates.json").read_text(encoding="utf-8"))
            release = next((x["release_date"] for x in prev["games"] if x["appid"] == appid), None)
        else:
            news = fetch_news(appid)
            release = fetch_release_date(appid)
            try:
                hist = fetch_histogram(appid)
            except Exception as e:  # 히스토그램은 참고용이라 실패해도 진행
                hist = None
                print(f"[warn] histogram {appid}: {e}")
        wins = build_windows(news, release, hist, rule["days"], rule["exclude_first_days_after_release"])
        (out_dir / f"patch_news_{appid}.json").write_text(
            json.dumps(news, ensure_ascii=False, indent=1), encoding="utf-8")
        if hist:
            (out_dir / f"review_histogram_{appid}.json").write_text(
                json.dumps(hist, ensure_ascii=False, indent=1), encoding="utf-8")
        summary["games"].append({
            "role": g["role"], "name": g["name"], "appid": appid, "release_date": release,
            "news_items": len(news), "patch_items": sum(is_patch(n) for n in news),
            "histogram_rollup": hist.get("rollup_type") if hist else None,
            "windows": [asdict(w) for w in wins],
        })
    (out_dir / "patch_candidates.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "patch_candidates.md").write_text(to_markdown(summary), encoding="utf-8")
    return summary


def to_markdown(summary: dict) -> str:
    lines = ["# 패치 날짜와 T1 묶음 후보", "",
             f"- 확인 시각(UTC): {summary['checked_at']}",
             "- 규칙(A2): 패치 후 30일, 다음 패치 전날까지, 출시 직후 30일 제외",
             "- '비추천(참고)'는 상점 히스토그램 기준 전체 언어 추정치다. 영어·한국어 150건 판정은 4단계 수집 후 한다.", ""]
    for g in summary["games"]:
        lines += [f"## {g['name']} ({g['appid']}, {g['role']})", "",
                  f"- 출시일: {g['release_date']} · 공지 {g['news_items']}건 중 패치성 {g['patch_items']}건 · 히스토그램 단위: {g['histogram_rollup']}", "",
                  "| 패치일 | 공지 제목 | 기간 | 일수 | 다음 패치로 잘림 | 비추천(참고) | 제외 사유 |",
                  "|---|---|---|---|---|---|---|"]
        for w in g["windows"]:
            title = w["title"].replace("|", "/")[:60]
            lines.append(f"| {w['patch_date']} | {title} | {w['start']}–{w['end']} | {w['days']} | "
                         f"{'예' if w['cut_by_next_patch'] else ''} | {w['hist_down_est'] if w['hist_down_est'] is not None else '-'} | {w['excluded']} |")
        lines.append("")
    return "\n".join(lines)
