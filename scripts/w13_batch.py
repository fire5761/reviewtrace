"""13주차: 보조 게임 키워드 잠정 분류 배치 (AT-04 장애 복구 · AT-07 진행 중 화면).

  python scripts/w13_batch.py                      # 센고쿠 다이너스티 773건, 키워드 잠정 라벨
  python scripts/w13_batch.py --llm                # LLM 참고 라벨도 함께(로컬 Ollama, 리뷰당 약 3초)
  python scripts/w13_batch.py --delay 0.1          # 시연용: 진행 화면을 볼 수 있게 리뷰마다 잠깐 쉰다
  python scripts/w13_batch.py --fail-at 300        # AT-04 장애 주입: 300번째 리뷰 처리 때 공급자 오류(429)를 일으킨다
  python scripts/w13_batch.py --reset              # 체크포인트를 지우고 처음부터(이력·DB 는 그대로)

같은 명령을 다시 실행하면 체크포인트(runs/kw-sengoku-v1/kw_trace.jsonl)에서 리뷰 ID 기준으로 이어 간다.
집계 DB 는 끝까지 성공했을 때만 바꾼다. 결과: data/agg/reviewtrace_sub_v1.duckdb, batch_state_sengoku.json
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reviewtrace.baseline_keywords import KeywordClassifier  # noqa: E402
from reviewtrace.games import load_items, make_llm  # noqa: E402
from reviewtrace.kwbatch import FaultInjector, run  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="sengoku")
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--delay", type=float, default=0.0)
    ap.add_argument("--fail-at", type=int)
    ap.add_argument("--fail-code", default="provider_http_429")
    ap.add_argument("--reset", action="store_true")
    args = ap.parse_args()
    cfg = json.loads((ROOT / "config" / "service_v1.json").read_text(encoding="utf-8"))
    gc = cfg["games"][args.game]
    if gc["role"] == "main":
        sys.exit("STOP 주 게임은 w13_keyword_switch.py 로 만든다(시험셋 사람 검토 이력 포함)")
    params = json.loads((ROOT / "data" / "baseline" / "baseline_params.json").read_text(encoding="utf-8"))["A"]
    kw = ROOT / "config" / "keywords_v1.json"
    if hashlib.sha256(kw.read_bytes()).hexdigest()[:16] != params["sha256_16"]:
        sys.exit("STOP 키워드 사전 해시가 8단계 고정값과 다르다")
    kc = KeywordClassifier(kw, min_hits=params["min_hits"])
    items, meta = load_items(ROOT, gc["role"])
    run_dir = ROOT / "runs" / gc["run"]
    ckpt = run_dir / "kw_trace.jsonl"
    if args.reset and ckpt.exists():
        ckpt.replace(ckpt.with_suffix(".jsonl.bak"))  # Windows 에서도 이전 백업을 덮어쓴다
    llm = None
    if args.llm:
        classify, probe, _ = make_llm(ROOT, environment="batch", release=gc["run"])
        if not probe()["reachable"]:
            print("주의: Ollama 에 연결되지 않았다. 첫 호출에서 장애로 멈춘다.")
        llm = lambda it: classify(it["review"], review_id=it["review_id"], split="sub")  # noqa: E731
    print(f"{meta['game']} {len(items)}건 배치 시작 (이어 하기: {ckpt.exists()}, LLM 참고: {bool(llm)})")
    st = run(items, kc, game=args.game, run_id=gc["run"], run_dir=run_dir, state_path=ROOT / gc["state"],
             db_path=ROOT / gc["db"], llm=llm, fault=FaultInjector(args.fail_at, args.fail_code) if args.fail_at else None,
             delay=args.delay)
    if st["status"] == "failed":
        print(f"장애: {st['error_code']} ({st['failed_at']}), {st['done']}/{st['total']}건까지 저장. "
              "화면은 직전 성공 결과를 유지한다. 같은 명령으로 다시 실행하면 이어서 처리한다.")
        sys.exit(1)
    ls = st["last_success"]
    print(f"성공: {ls['rows']}건 집계 반영, 누락 {ls['missing']}건, 이어 하기 시작점 {st['resumed_from']}건 ({ls['finished_at']})")


if __name__ == "__main__":
    main()
