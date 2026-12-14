"""14주차: 새 확인셋 eval-v2 100건 뽑기.  python scripts/w14_make_holdout.py

시험셋 eval-v1 은 14단계에서 한 번 썼으므로, 프롬프트 v3 실험은 새 확인셋으로 본다.
묶음 A·B 에서 개발셋·시험셋에 없는 리뷰로 50건씩, 5단계와 같은 층화(언어 × 플레이 시간). 한 번만 뽑는다.
결과: data/splits/eval_v2_ids.csv, eval_v2_summary.json (리뷰 ID·층 정보만, 본문 없음)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reviewtrace.split import run_holdout  # noqa: E402

s = run_holdout(ROOT)
print(json.dumps(s, ensure_ascii=False))
print("완료: data/splits/eval_v2_ids.csv")
