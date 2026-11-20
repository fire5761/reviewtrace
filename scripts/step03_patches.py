"""3단계 실행: python scripts/step03_patches.py  (--offline: 받은 파일로 다시 계산)

결과: data/manifest/patch_candidates.md (사람이 읽는 표), patch_candidates.json,
      patch_news_<appid>.json, review_histogram_<appid>.json, logs/step03.log
"""
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reviewtrace.patches import run  # noqa: E402

log = ROOT / "logs" / "step03.log"
try:
    s = run(ROOT / "config" / "games.json", ROOT / "data" / "manifest", offline="--offline" in sys.argv)
    msg = "OK " + ", ".join(
        f"{g['name']}: 패치성 공지 {g['patch_items']}건, 후보 {sum(1 for w in g['windows'] if not w['excluded'])}개"
        for g in s["games"])
except Exception:
    msg = "FAIL\n" + traceback.format_exc()
log.write_text(msg + "\n", encoding="utf-8")
print(msg)
