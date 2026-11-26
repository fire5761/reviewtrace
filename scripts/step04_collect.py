"""4단계 실행: python scripts/step04_collect.py  (--offline: 이미 받은 원문으로 정제·집계만 다시)

결과: data/raw/*.jsonl, data/clean/*.jsonl (저장소 제외)
      data/manifest/data_manifest.json, logs/pii_check.log, logs/step04.log (저장소 포함)
"""
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reviewtrace.collect import run  # noqa: E402

log_path = ROOT / "logs" / "step04.log"
lines = []


def log(msg):
    print(msg, flush=True)
    lines.append(msg)
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


try:
    m = run(ROOT, offline="--offline" in sys.argv, log=log)
    for g in m["games"]:
        log(f"OK {g['name']}: 수집 {g['collected_total']}건 → 정제 {g['clean_total']}건, 제외 {g['excluded']}")
        if "t1_pair" in g:
            c = g["t1_pair"]["chosen"]
            log("   묶음 A·B: " + (f"{c['A']}({c['nA']}건) · {c['B']}({c['nB']}건), 차이 {c['diff']:.1%}" if c
                                  else "조건을 만족하는 쌍 없음 → 결정 필요"))
except Exception:
    log("FAIL\n" + traceback.format_exc())
