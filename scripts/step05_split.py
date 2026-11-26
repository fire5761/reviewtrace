"""5단계 실행: python scripts/step05_split.py

결과: data/splits/dev_v1_ids.csv, eval_v1_ids.csv, split_summary.json (리뷰 ID·층 정보만, 본문 없음)
      logs/step05.log
"""
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reviewtrace.split import run  # noqa: E402

lines = []
try:
    s = run(ROOT)
    lines.append(f"OK 모집단 {s['population']} → 추출 {s['counts']}")
    lines.append(f"   개발셋·시험셋 ID 중복 {s['id_overlap_dev_eval']}건, 같은 ID 두 번 {s['duplicate_ids']}건")
    lines.append("   언어 " + json.dumps(s["by_split_language"], ensure_ascii=False))
    lines.append("   플레이 시간 " + json.dumps(s["by_split_playtime"], ensure_ascii=False))
except Exception:
    lines.append("FAIL\n" + traceback.format_exc())
print("\n".join(lines))
(ROOT / "logs" / "step05.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
