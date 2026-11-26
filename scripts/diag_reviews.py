"""수집 실패 진단: 같은 요청을 여러 방식으로 보내 응답 상태·형식을 기록한다.
결과: logs/diag_reviews.log"""
import json
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
URL = "https://store.steampowered.com/appreviews/1030300"
BASE = {"json": 1, "filter": "recent", "language": "english", "review_type": "negative",
        "purchase_type": "all", "num_per_page": 100}
UA = {"User-Agent": "reviewtrace-course-project/0.1"}
cases = [
    ("1 현재 방식(cursor=* 인코딩)", lambda: requests.get(URL, params={**BASE, "cursor": "*"}, headers=UA, timeout=30)),
    ("2 cursor 생략", lambda: requests.get(URL, params=BASE, headers=UA, timeout=30)),
    ("3 URL 직접 작성(cursor=*)", lambda: requests.get(URL + "?json=1&filter=recent&language=english&review_type=negative&purchase_type=all&num_per_page=100&cursor=*", headers=UA, timeout=30)),
    ("4 User-Agent 기본값", lambda: requests.get(URL, params={**BASE, "cursor": "*"}, timeout=30)),
    ("5 filter=all, num_per_page=20", lambda: requests.get(URL, params={**BASE, "filter": "all", "num_per_page": 20, "cursor": "*"}, headers=UA, timeout=30)),
    ("6 최소 요청(json=1만)", lambda: requests.get(URL, params={"json": 1}, headers=UA, timeout=30)),
]
out = []
for name, f in cases:
    try:
        r = f()
        line = f"{name}: status={r.status_code} type={r.headers.get('Content-Type')} final_url={r.url[:160]} len={len(r.content)}"
        try:
            d = r.json()
            line += f" | JSON success={d.get('success')} reviews={len(d.get('reviews') or [])} summary={json.dumps(d.get('query_summary'), ensure_ascii=False)[:200]}"
        except ValueError:
            line += " | NOT JSON: " + r.text[:300].replace("\n", " ")
    except Exception as e:
        line = f"{name}: 예외 {e!r}"
    out.append(line)
    print(line)
(ROOT / "logs" / "diag_reviews.log").write_text("\n".join(out) + "\n", encoding="utf-8")
