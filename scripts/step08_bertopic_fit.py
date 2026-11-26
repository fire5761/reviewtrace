"""8단계-1: BERTopic 학습과 토픽 내보내기.  python scripts/step08_bertopic_fit.py

결과: data/baseline/bertopic_topics.csv, bertopic_assign.json, bertopic_fit_summary.json (저장소 포함, 본문 없음)
      data/clean/bertopic_repr_docs.json (대표 리뷰 본문, 저장소 제외), logs/step08_bertopic.log
"""
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
log_path = ROOT / "logs" / "step08_bertopic.log"
lines = []


def log(m):
    print(m, flush=True)
    lines.append(str(m))
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


try:
    import bertopic
    import sentence_transformers
    log(f"bertopic {bertopic.__version__}, sentence-transformers {sentence_transformers.__version__}")
    from reviewtrace.baseline_bertopic import fit_and_export
    log("OK " + json.dumps(fit_and_export(ROOT, log=log), ensure_ascii=False))
except Exception:
    log("FAIL\n" + traceback.format_exc())
