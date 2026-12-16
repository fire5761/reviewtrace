"""13주차 화면 서버.  python scripts/serve.py  → 브라우저에서 http://127.0.0.1:8000

- 원문이 화면에 나오므로 127.0.0.1 에만 연다(A8). 원문은 PC 메모리에서만 읽는다.
- --no-llm: '새 리뷰 넣어 보기'에서 LLM 참고 라벨을 부르지 않는다(Ollama 가 꺼져 있을 때).
"""
import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import uvicorn  # noqa: E402

from reviewtrace.app import SERVICE_VERSION, create_app, load_llm_accuracy, load_summary  # noqa: E402
from reviewtrace.baseline_keywords import KeywordClassifier  # noqa: E402
from reviewtrace.games import build_games, make_llm  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--port", type=int)
    args = ap.parse_args()
    cfg = json.loads((ROOT / "config" / "service_v1.json").read_text(encoding="utf-8"))
    params = json.loads((ROOT / "data" / "baseline" / "baseline_params.json").read_text(encoding="utf-8"))["A"]
    kw = ROOT / "config" / "keywords_v1.json"
    if hashlib.sha256(kw.read_bytes()).hexdigest()[:16] != params["sha256_16"]:
        sys.exit("STOP 키워드 사전 해시가 8단계 고정값과 다르다")
    kc = KeywordClassifier(kw, min_hits=params["min_hits"])
    llm = probe = None
    llm_info = {}
    if not args.no_llm:
        classify, probe, llm_cfg = make_llm(ROOT, environment="service", release=SERVICE_VERSION)
        llm = lambda text: classify(text)  # noqa: E731
        llm_info = {"llm_model": llm_cfg["model"], "llm_prompt": llm_cfg["prompt_version"]}
    cfg["versions"] = {"aggregation": "aggregation_v2", "keywords": f"keywords_v1 ({params['sha256_16']}, min_hits {params['min_hits']})",
                       **llm_info}
    cfg["type_names"] = {t["id"]: t["name"] for t in
                         json.loads((ROOT / "config" / "types.json").read_text(encoding="utf-8"))["types"]}
    games = build_games(ROOT, cfg)
    app = create_app(cfg, games, kc, llm=llm, llm_probe=probe, summary=load_summary(ROOT),
                     llm_accuracy=load_llm_accuracy(ROOT, cfg["summary_game"]),
                     web_dir=ROOT / "src" / "reviewtrace" / "web")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(ROOT / "logs" / "serve_access.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    print(f"ReviewTrace {SERVICE_VERSION}: http://{cfg['host']}:{args.port or cfg['port']}  (끄려면 Ctrl+C)")
    uvicorn.run(app, host=cfg["host"], port=args.port or cfg["port"], log_level="warning")


if __name__ == "__main__":
    main()
