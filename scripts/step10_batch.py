"""10단계: 주 게임 비추천 배치 + trace, 비용 첫 측정, 표본 부족 기준 비교.

실행:
  python scripts/step10_batch.py --limit 20          # 점검(앞 20건, 별도 run, 결과 고정 안 함)
  python scripts/step10_batch.py                     # 새 배치 시작 (run_id 를 화면·로그에 출력)
  python scripts/step10_batch.py --resume RUN_ID     # 멈춘 배치 이어서 (이미 기록된 리뷰는 건너뜀)
  python scripts/step10_batch.py --resume RUN_ID --retry-failed   # 분류실패만 리뷰 ID 기준 재분류
  python scripts/step10_batch.py --summarize RUN_ID  # 모델을 부르지 않고 보고서만 다시 만든다

- 9단계에서 고정한 config/llm_v1.json 을 그대로 쓴다. 프롬프트 해시·모델 digest 가 다르면 멈춘다.
- 순서: 묶음 A → 묶음 B → 묶음 밖. Ctrl+C 로 멈추면 거기까지 저장되고 --resume 으로 이어 간다.
- 공급자 오류가 5건 연속이면 '장애'로 보고 멈춘다(남은 리뷰를 실패로 채우지 않는다).
- GPU 전력은 nvidia-smi 로 15초마다 재서 에너지(Wh)를 계산한다. 없으면 시간만 쓴다.
- Windows 에서는 배치 중 절전 모드로 들어가지 않게 한다(끝나면 원래대로).
- Langfuse 에는 리뷰 ID 해시로 고른 10% 표본만 보낸다(--langfuse-sample). 로컬 trace.jsonl 은 전부 남는다.

결과(PC에만): runs/<run_id>/trace.jsonl, sessions.jsonl, gpu_power.csv
결과(저장소): data/llm/batch_<run_id>/{manifest,summary}.json·pred.csv, config/aggregation_v1.json,
             docs/batch_report_v1.md, docs/cost_report.md, logs/step10_batch.log
"""
import argparse
import csv
import json
import platform
import shutil
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reviewtrace.batch import (MIN_SAMPLES, append_trace, cost_table, gpu_energy_wh, langfuse_sampled,  # noqa: E402
                               load_batch_items, min_sample_compare, peak_days, read_trace, status_summary,
                               todo, write_pred)
from reviewtrace.classify import classify_one  # noqa: E402
from reviewtrace.ollama_client import OllamaClient, ProviderError  # noqa: E402
from reviewtrace.prompts import build_prompt  # noqa: E402
from reviewtrace.tracing import Tracer, read_env  # noqa: E402

CFG = ROOT / "config" / "llm_v1.json"
OUT = ROOT / "data" / "llm"
MIN_SAMPLE_DEFAULT = 30
BREAKER = 5
PROGRESS_EVERY = 25
# 비용 가정 (조사일 2026-11-30). 로컬 실행이라 실제 API 청구는 0원이다.
PRICES = {"haiku_in_usd_per_m": 0.10, "haiku_out_usd_per_m": 0.50, "batch_discount": 0.5,
          "price_source": "platform.claude.com/docs/en/about-claude/pricing (Claude Haiku 5.5, 프롬프트 10만 토큰 이하)",
          "krw_per_kwh": 228.6, "kwh_source": "주택용 저압 2단계 214.6원 + 기후환경 9원 + 연료비조정 5원 (부가세·기금 제외, 가정)",
          "usd_krw": 1400, "usd_krw_note": "가정", "monthly_budget_krw": 30000}
LOG = ROOT / "logs" / "step10_batch.log"


def log(m, also_file=True):
    print(m, flush=True)
    if also_file:
        LOG.parent.mkdir(exist_ok=True)
        with LOG.open("a", encoding="utf-8", newline="\n") as f:
            f.write(str(m) + "\n")


def dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


class GpuPower(threading.Thread):
    def __init__(self, path: Path, every: float = 15):
        super().__init__(daemon=True)
        self.exe = shutil.which("nvidia-smi")
        self.path, self.every, self.samples, self.stop_ev = path, every, [], threading.Event()

    def read(self):
        try:
            out = subprocess.run([self.exe, "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
            return float(out[0])
        except Exception:  # noqa: BLE001
            return None

    def run(self):
        while not self.stop_ev.is_set():
            w = self.read()
            if w is not None:
                t = time.time()
                self.samples.append((t, w))
                with self.path.open("a", encoding="utf-8", newline="\n") as f:
                    f.write(f"{t:.1f},{w}\n")
            self.stop_ev.wait(self.every)


def keep_awake(on: bool) -> None:
    """Windows 에서 배치 중 절전 모드로 들어가지 않게 한다(화면은 꺼져도 된다)."""
    if platform.system() != "Windows":
        return
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (0x00000001 if on else 0))
    except Exception:  # noqa: BLE001
        pass


def check_frozen(cfg: dict, client: OllamaClient) -> tuple[dict, str | None]:
    prompt = build_prompt(ROOT, cfg["prompt_version"], cfg["guide_version"])
    if prompt["sha256"] != cfg["prompt_sha256"]:
        return prompt, f"프롬프트 해시가 고정값과 다르다 ({prompt['sha256'][:12]} ≠ {cfg['prompt_sha256'][:12]})"
    info = client.probe()
    if info["digest"] != cfg["model_digest"]:
        return prompt, f"모델 digest 가 고정값과 다르다 ({str(info['digest'])[:12]} ≠ {cfg['model_digest'][:12]})"
    return prompt, None


def run_batch(args) -> str | None:
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    client = OllamaClient(cfg["model"], options=dict(cfg["options"]))
    try:
        prompt, err = check_frozen(cfg, client)
    except ProviderError as e:
        log(f"STOP Ollama 에 연결하지 못했다 ({e.code}). Ollama 앱을 켠다.")
        return None
    if err:
        log(f"STOP {err}. 9단계 고정값과 같은 조건에서만 배치를 돌린다.")
        return None
    items, meta = load_batch_items(ROOT)
    if args.limit:
        items = items[:args.limit]
    started = datetime.now(timezone.utc)
    run_id = args.resume or ("s10-" + started.strftime("%Y%m%dT%H%M%SZ") + ("-smoke" if args.limit else ""))
    run_dir = ROOT / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    trace_path = run_dir / "trace.jsonl"
    done = read_trace(trace_path)
    queue = todo(items, done, args.retry_failed)
    tracer = Tracer(read_env(ROOT / ".env"), environment="batch", release=run_id, enabled=not args.no_langfuse)
    log(f"run_id={run_id} · {cfg['model']} {cfg['prompt_version']} 기준 {cfg['confidence_threshold']} · "
        f"전체 {len(items)}건 · 기록됨 {len(done)}건 · 이번에 {len(queue)}건 · "
        f"Langfuse {'켜짐(표본 ' + str(args.langfuse_sample) + ')' if tracer.enabled else '꺼짐 (' + str(tracer.error) + ')'}")
    if not queue:
        log("할 일이 없다.")
        return run_id
    gpu = GpuPower(run_dir / "gpu_power.csv")
    if gpu.exe:
        gpu.start()
    else:
        log("nvidia-smi 를 찾지 못해 GPU 전력은 재지 않는다.")
    keep_awake(True)
    t0, n, streak, stopped = time.time(), 0, 0, None
    counts = {}
    try:
        with trace_path.open("a", encoding="utf-8", newline="\n") as f:
            for it in queue:
                tr = tracer if langfuse_sampled(it["review_id"], args.langfuse_sample) else None
                r = classify_one(client, prompt, it["review_id"], it["review"], run_id=run_id, split="batch",
                                 threshold=cfg["confidence_threshold"], tracer=tr)
                r["period"] = it["period"]
                append_trace(f, r)
                n += 1
                counts[r["status"]] = counts.get(r["status"], 0) + 1
                provider_fail = r["status"] == "failed" and str(r["error_code"]).startswith("provider_")
                streak = streak + 1 if provider_fail else 0
                if r["status"] == "failed":
                    log(f"  실패 {it['review_id']} ({it['period']}) {r['error_code']}")
                if streak >= BREAKER:
                    stopped = f"공급자 오류 {BREAKER}건 연속 ({r['error_code']}) — 장애로 보고 멈춘다"
                    break
                if n % PROGRESS_EVERY == 0 or n == len(queue):
                    el = time.time() - t0
                    rate = n / el * 3600
                    eta = (len(queue) - n) / (n / el) if n else 0
                    log(f"  {n}/{len(queue)} ({it['period']}) · {rate:.0f}건/시간 · 남은 시간 {eta/3600:.1f}시간 · {counts}")
    except KeyboardInterrupt:
        stopped = "사용자가 멈췄다 (Ctrl+C)"
    finally:
        gpu.stop_ev.set()
        keep_awake(False)
        tracer.flush()
        ended = time.time()
        sess = {"started_at": started.isoformat(timespec="seconds"),
                "ended_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "wall_seconds": round(ended - t0, 1), "processed": n, "retry_failed": args.retry_failed,
                "gpu_wh": gpu_energy_wh(gpu.samples), "gpu_samples": len(gpu.samples),
                "gpu_mean_w": round(sum(w for _, w in gpu.samples) / len(gpu.samples), 1) if gpu.samples else None,
                "stopped": stopped, "langfuse": {"enabled": tracer.enabled, "error": tracer.error,
                                                 "sample": args.langfuse_sample},
                "python": platform.python_version(), "ollama": client.info}
        with (run_dir / "sessions.jsonl").open("a", encoding="utf-8", newline="\n") as sf:
            sf.write(json.dumps(sess, ensure_ascii=False) + "\n")
    if stopped:
        log(f"멈춤: {stopped}. 이어서 하려면: python scripts\\step10_batch.py --resume {run_id}")
    else:
        log(f"이번 세션 완료: {n}건, {(time.time() - t0)/3600:.2f}시간")
    return run_id


def summarize(run_id: str, smoke: bool) -> None:
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    run_dir = ROOT / "runs" / run_id
    items, meta = load_batch_items(ROOT)
    recs = read_trace(run_dir / "trace.jsonl")
    sessions = [json.loads(x) for x in (run_dir / "sessions.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    done_items = [x for x in items if x["review_id"] in recs]
    by_p = {}
    for x in done_items:
        by_p.setdefault(x["period"], []).append(recs[x["review_id"]])
    allrecs = [recs[x["review_id"]] for x in done_items]
    overall = status_summary(allrecs)
    per_period = {p: status_summary(v) for p, v in by_p.items()}
    wall = sum(s["wall_seconds"] for s in sessions)
    processed = sum(s["processed"] for s in sessions)
    whs = [s["gpu_wh"] for s in sessions if s["gpu_wh"] is not None]
    gpu_wh = sum(whs) if whs and len(whs) == len(sessions) else None
    # 비용은 세션에서 실제로 부른 건수(재분류 포함) 기준으로 낸다
    tok_in = sum(r["input_tokens"] for r in allrecs)
    tok_out = sum(r["output_tokens"] for r in allrecs)
    cost = cost_table(processed, sum(r["schema_ok"] for r in allrecs), wall, tok_in, tok_out, gpu_wh, PRICES)
    peaks = peak_days(items)
    compare = min_sample_compare({p: by_p[p] for p in ("A", "B") if p in by_p})
    summary = {"run_id": run_id, "coverage": {"done": len(done_items), "total": len(items),
                                              "by_period_done": {p: len(v) for p, v in by_p.items()},
                                              "by_period_total": {p: sum(1 for x in items if x["period"] == p)
                                                                  for p in ("A", "B", "묶음 밖")}},
               "overall": overall, "per_period": per_period, "cost": cost, "peaks": peaks,
               "min_sample_compare": compare, "sessions": sessions, "prices": PRICES}
    if smoke:
        dump(run_dir / "summary.json", summary)
        log(f"점검 요약: runs/{run_id}/summary.json (결과 고정 안 함)")
        return
    d = OUT / f"batch_{run_id}"
    manifest = {"run_id": run_id, "step": 10, "config": cfg, "game": meta["game"], "appid": meta["appid"],
                "bundles": meta["bundles"], "order": "묶음 A → 묶음 B → 묶음 밖, 작성 시각 순",
                "data_manifest_created_at": json.loads((ROOT / "data" / "manifest" / "data_manifest.json").read_text(encoding="utf-8"))["created_at"],
                "sessions": sessions, "note": "시험셋 리뷰도 묶음 안에 있어 배치에 포함된다. 정답과 비교하지 않았다(평가는 14단계 1회)."}
    dump(d / "manifest.json", manifest)
    dump(d / "summary.json", summary)
    write_pred(d / "pred.csv", items, recs)
    agg = {"fixed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "from_run": run_id,
           "min_sample": MIN_SAMPLE_DEFAULT, "confirmed_basis": "auto_confirmed (사람 검토 결과가 생기면 human_confirmed·human_corrected 포함)",
           "rank_types": "T01–T09 (T10 기타는 따로 보고)",
           "rule": "기획서 가정값 30을 유지한다. 10·30·50 비교는 근거로 남기고, 30에서 순위 대상이 3개 미만인 묶음은 T1 규칙대로 30건 이상 유형까지만 결론을 낸다."}
    dump(ROOT / "config" / "aggregation_v1.json", agg)
    write_reports(summary, cfg, d)
    log(f"요약 완료: {d.relative_to(ROOT)}, docs/batch_report_v1.md, docs/cost_report.md, config/aggregation_v1.json")


def pct(x):
    return "—" if x is None else f"{x:.1%}"


def write_reports(s, cfg, d):
    cov, ov, c = s["coverage"], s["overall"], s["cost"]
    L = ["# 주 게임 배치 결과 (10단계)", "",
         f"- 실행 {s['run_id']} · {cfg['model']} · {cfg['prompt_version']} · 확신 기준 {cfg['confidence_threshold']} (9단계 고정값)",
         f"- 처리 {cov['done']:,} / {cov['total']:,}건 (묶음 A {cov['by_period_done'].get('A', 0)}/{cov['by_period_total']['A']}, "
         f"B {cov['by_period_done'].get('B', 0)}/{cov['by_period_total']['B']}, 묶음 밖 {cov['by_period_done'].get('묶음 밖', 0)}/{cov['by_period_total']['묶음 밖']})",
         f"- 세션 {len(s['sessions'])}번, 실행 시간 합계 {c['wall_hours']:.2f}시간, API 비용 0원",
         "- 시험셋 리뷰도 묶음 안에 있어 배치에 들어갔지만 정답과 비교하지 않았다. 평가는 14단계에서 한 번만 한다.", "",
         "## 1. 상태와 형식", "",
         "| 구간 | 건수 | 자동 확정 | 검토 대기 | 실패 | 형식 통과 | 검토 대기 비율 | 근거 원문 일치 | 검토 대기 사유 (낮은 확신 / 반어 / 근거) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for name, x in [("전체", ov)] + [(p, s["per_period"][p]) for p in ("A", "B", "묶음 밖") if p in s["per_period"]]:
        pr = x["pending_reasons"]
        L.append(f"| {name} | {x['n']:,} | {x['status'].get('auto_confirmed', 0):,} | {x['status'].get('pending_review', 0):,} | "
                 f"{x['status'].get('failed', 0)} | {pct(x['schema_pass_rate'])} | {pct(x['review_queue_ratio'])} | {pct(x['evidence_verbatim_rate'])} | "
                 f"{pr.get('low_confidence', 0)} / {pr.get('sarcasm_suspected', 0)} / {pr.get('evidence_not_verbatim', 0)} |")
    L += ["", f"- 형식 통과 목표 99%(A8 배포 게이트) 대비: {pct(ov['schema_pass_rate'])}. 오류 코드: {ov['error_codes'] or '없음'}, 공급자 재시도 {ov['provider_retries']}번.",
          f"- 검토 대기 20%(B3) 대비: {pct(ov['review_queue_ratio'])}.", "",
          "## 2. 표본 부족 기준 비교 (확정 기준 집계, A7)", "",
          "| 묶음 | 확정 리뷰 | 기준 | 순위 대상 유형 수 | 상위 3 | 표본 부족 유형 | 3·4위 동률 | 기타(T10) |", "|---|---|---|---|---|---|---|---|"]
    for p, x in s["min_sample_compare"].items():
        for k in map(str, MIN_SAMPLES):
            r = x["by_min_n"][k]
            L.append(f"| {p} | {x['n_confirmed']} | {k} | {r['n_ranked']} | {', '.join(f'{t}({n})' for t, n in r['ranked'][:3]) or '없음'} | "
                     f"{', '.join(r['insufficient']) or '없음'} | {'예' if r['tie_3_4'] else '아니오'} | {r['other_T10']} |")
    L += ["", "참고로 전체 포함 집계(검토 대기 포함)의 30건 기준 상위 3:"]
    for p, x in s["min_sample_compare"].items():
        r = x["all_inclusive_by_min_n"]["30"]
        L.append(f"- 묶음 {p}: {', '.join(f'{t}({n})' for t, n in r['ranked'][:3]) or '없음'} (순위 대상 {r['n_ranked']}개)")
    L += ["", f"고정: 표본 부족 기준 {MIN_SAMPLE_DEFAULT}건 (`config/aggregation_v1.json`). 이 표는 시험셋을 보기 전에 만들었다.", ""]
    (ROOT / "docs" / "batch_report_v1.md").write_text("\n".join(L), encoding="utf-8", newline="\n")

    p1, pk = c["per_1k"], s["peaks"]
    P = s["prices"]
    month_n = max(pk["by_month"].values()) if pk["by_month"] else 0
    hours_month = month_n / c["throughput_per_hour"] if c["throughput_per_hour"] else None
    C = ["# 비용 보고 (1차, 10단계)", "",
         f"- 기준 실행 {s['run_id']} · {cfg['model']} (로컬 Ollama, RTX 4060 Ti 8GB) · 분류 호출 {c['n_done']:,}건 (재분류 포함), 유효 결과 {c['n_valid']:,}건",
         "- 실제 API 청구는 0원이다. 로컬 모델의 비용은 시간과 GPU 전력으로 재고, API를 썼다면 얼마였을지는 같은 토큰 수에 공개 단가를 곱해 참고로 적는다.",
         "- 토큰 수는 qwen2.5 토크나이저 기준이라 Claude 토큰 수와 다르다(대략값).", "",
         "## 1. 1천 건당", "",
         "| 항목 | 값 |", "|---|---|",
         f"| 처리 시간 | {p1['hours']:.2f}시간 (처리량 {c['throughput_per_hour']:,.0f}건/시간) |",
         f"| 입력 / 출력 토큰 | {p1['input_tokens']:,} / {p1['output_tokens']:,} |",
         f"| GPU 전력량 | {str(p1['gpu_kwh']) + ' kWh' if 'gpu_kwh' in p1 else '측정 안 됨'} |",
         f"| GPU 전기요금 (가정 단가 {P['krw_per_kwh']}원/kWh) | {p1.get('gpu_electricity_krw', '—')}원 |",
         "| 실제 API 비용 | 0원 |",
         f"| 참고: Claude Haiku 5.5 일반 / Batch API | ${p1['hypothetical_haiku_usd']:.3f} / ${p1['hypothetical_haiku_batch_usd']:.3f} (약 {p1['hypothetical_haiku_usd']*P['usd_krw']:.0f}원 / {p1['hypothetical_haiku_batch_usd']*P['usd_krw']:.0f}원) |",
         "", "## 2. 처리량과 급증", "",
         f"- 수집 기간 중 하루 최대 비추천: {pk['peak_day'][0]} {pk['peak_day'][1]:,}건 → 이 PC로 {pk['peak_day'][1] / c['throughput_per_hour']:.1f}시간. 야간 배치(8시간) 안에 끝나는지: {'예' if pk['peak_day'][1] / c['throughput_per_hour'] <= 8 else '아니오'}",
         f"- 월 최대 {month_n:,}건 기준 월 처리 시간 {hours_month:.1f}시간" if hours_month else "",
         f"- 월 예산 {P['monthly_budget_krw']:,}원(가정) 대비: 로컬은 전기요금만 들고, Haiku 5.5 Batch API로 바꿔도 월 최대 건수 기준 약 {month_n/1000*p1['hypothetical_haiku_batch_usd']*P['usd_krw']:,.0f}원이다.",
         "", "## 3. 가정과 출처", "",
         f"- API 단가: {P['price_source']} — 입력 ${P['haiku_in_usd_per_m']}/100만, 출력 ${P['haiku_out_usd_per_m']}/100만, Batch 50% 할인.",
         f"- 전기 단가: {P['kwh_source']}. GPU 전력만 쟀고 CPU·모니터 등은 빠졌다.",
         f"- 환율: 1달러 = {P['usd_krw']:,}원 ({P['usd_krw_note']}).",
         "- 1천 건당 비용 상한은 이 측정을 보고 정한다(A8). 사람 검토 시간은 원가에서 뺐다.", ""]
    (ROOT / "docs" / "cost_report.md").write_text("\n".join(x for x in C if x is not None), encoding="utf-8", newline="\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--summarize")
    ap.add_argument("--no-langfuse", action="store_true")
    ap.add_argument("--langfuse-sample", type=float, default=0.1)
    args = ap.parse_args()
    if args.summarize:
        summarize(args.summarize, smoke=args.summarize.endswith("-smoke"))
        return
    run_id = run_batch(args)
    if run_id:
        summarize(run_id, smoke=bool(args.limit))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log("ERROR\n" + traceback.format_exc())
        raise
