"""새 리뷰 API(IUserReviewsService/GetAppReviews) 진단.
store.steampowered.com/appreviews 가 2026-10-22에 종료되어 상점 첫 화면으로 돌아가므로,
새 API의 매개변수 형식(review_type 값, languages 형식)을 확인한다. 결과: logs/diag_reviews2.log"""
import json
import time
from collections import Counter
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
URL = "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"
UA = {"User-Agent": "reviewtrace-course-project/0.1"}
BASE = {"appid": 1030300, "filter": 1, "purchase_type": 1, "num_per_page": 20, "cursor": "*"}
cases = [
    ("A languages=[english], review_type 없음", {"languages": ["english"]}),
    ("B languages=[english], review_type=1", {"languages": ["english"], "review_type": 1}),
    ("C languages=[english], review_type=2", {"languages": ["english"], "review_type": 2}),
    ("D languages=[koreana], review_type=2", {"languages": ["koreana"], "review_type": 2}),
    ("E languages=[english,koreana], review_type=2", {"languages": ["english", "koreana"], "review_type": 2}),
]
out = []
for name, extra in cases:
    body = {**BASE, **extra}
    try:
        r = requests.get(URL, params={"input_json": json.dumps(body)}, headers=UA, timeout=30, allow_redirects=False)
        line = f"{name}: status={r.status_code} type={r.headers.get('Content-Type')}"
        try:
            d = r.json().get("response", {})
            revs = d.get("reviews") or []
            up = Counter(x.get("voted_up") for x in revs)
            lang = Counter(x.get("language") for x in revs)
            keys = sorted(revs[0].keys()) if revs else []
            akeys = sorted((revs[0].get("author") or {}).keys()) if revs else []
            line += (f" | reviews={len(revs)} voted_up={dict(up)} languages={dict(lang)}"
                     f" cursor={'있음' if d.get('cursor') else '없음'}"
                     f" summary={json.dumps(d.get('query_summary'), ensure_ascii=False)[:250]}"
                     f" | review_keys={keys} author_keys={akeys}")
        except ValueError:
            line += " | NOT JSON: " + r.text[:200].replace("\n", " ")
    except Exception as e:
        line = f"{name}: 예외 {e!r}"
    out.append(line)
    print(line)
    time.sleep(2)
(ROOT / "logs" / "diag_reviews2.log").write_text("\n".join(out) + "\n", encoding="utf-8")
