"""9단계: 개발셋에서 분류 프롬프트·확신 기준을 고른다.  python scripts/step09_dev_compare.py

순서 (기획서 A4·B3, 미리 정한 규칙):
 1) 같은 모델(로컬 Ollama)·같은 설정으로 cls-v1, cls-v2 를 개발셋 50건에 돌린다. 바꾼 것은 프롬프트 하나.
 2) 프롬프트 선택: 개발셋 macro-F1(판정 가능 유형)이 높은 쪽. 단 cls-v2 가 cls-v1 보다
    0.02 이상 높지 않으면 더 단순한 cls-v1 을 고른다.
 3) 확신 기준: 0.5·0.6·0.7 중 검토 대기 비율 ≤ 20%(B3)인 값에서 자동 확정 오류율이 가장 낮은 값.
    같으면 낮은 기준(검토 대기가 적은 쪽). 20% 이하가 없으면 검토 대기가 가장 적은 값을 고르고 표시한다.
 4) 고른 값은 config/llm_v1.json 에 고정한다. 시험셋은 이 단계에서 쓰지 않는다.

옵션: --limit N(앞 N건만, 점검용·결과 고정 안 함)  --no-langfuse  --model 이름
결과(저장소): data/llm/step09_*.json, data/llm/pred_dev_*.csv, prompts/*.txt, config/llm_v1.json,
             docs/llm_dev_report.md, logs/step09.log
결과(PC에만): runs/<run_id>/<프롬프트>/trace.jsonl  (evidence_span 은 원문 인용이라 저장소에 올리지 않는다)
"""
import argparse
import csv
import hashlib
import json
import platform
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reviewtrace.classify import classify_one, confidence_bins, summarize, write_jsonl  # noqa: E402
from reviewtrace.evaluate import evaluate, load_labels  # noqa: E402
from reviewtrace.labeling import load_items  # noqa: E402
from reviewtrace.ollama_client import OllamaClient, ProviderError  # noqa: E402
from reviewtrace.prompts import VERSIONS, build_prompt  # noqa: E402
from reviewtrace.tracing import Tracer, read_env  # noqa: E402

THRESHOLDS = (0.5, 0.6, 0.7)
QUEUE_MAX = 0.20
TIE_MARGIN = 0.02
OUT = ROOT / "data" / "llm"
lines = []


def log(m):
    print(m, flush=True)
    lines.append(str(m))
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "step09.log").write_text("\n".join(lines) + "\n", encoding="utf-8")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def pick_threshold(summ: dict) -> tuple[float, bool]:
    ok = [t for t in THRESHOLDS if summ[t]["review_queue_ratio"] <= QUEUE_MAX]
    if not ok:
        return min(THRESHOLDS, key=lambda t: (summ[t]["review_queue_ratio"], t)), False
    err = lambda t: summ[t]["auto_confirmed_error_rate"] if summ[t]["auto_confirmed_error_rate"] is not None else 1.0  # noqa: E731
    return min(ok, key=lambda t: (err(t), t)), True


def pick_prompt(res: dict) -> str:
    v1, v2 = res["cls-v1"]["eval"]["macro_f1"], res["cls-v2"]["eval"]["macro_f1"]
    return "cls-v2" if v2 - v1 >= TIE_MARGIN else "cls-v1"


def write_pred(path: Path, recs: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["review_id", "labels", "other_note", "confidence", "sarcasm_suspected",
                    "evidence_ok", "schema_ok", "error_code", "model_calls", "latency_ms"])
        for r in recs:
            w.writerow([r["review_id"], ";".join(r["labels"]), r["other_note"], r["confidence"],
                        int(r["sarcasm_suspected"]), int(r["evidence_ok"]), int(r["schema_ok"]),
                        r["error_code"] or "", sum(1 for a in r["attempts"] if a.get("latency_ms") is not None),
                        r["latency_ms"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:7b-instruct")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-langfuse", action="store_true")
    args = ap.parse_args()
    started = datetime.now(timezone.utc)
    run_id = "s09-" + started.strftime("%Y%m%dT%H%M%SZ") + ("-smoke" if args.limit else "")
    log(f"run_id={run_id}")

    client = OllamaClient(args.model)
    try:
        info = client.probe()
    except ProviderError as e:
        log(f"STOP Ollama 에 연결하지 못했다 ({e.code}). Ollama 앱이 켜져 있는지 확인한다.")
        return
    log(f"Ollama {info['ollama_version']} · {info['model']} · {info['parameter_size']} {info['quantization']} · digest {str(info['digest'])[:12]}")

    tracer = Tracer(read_env(ROOT / ".env"), environment="dev", release=run_id,
                    enabled=not args.no_langfuse)
    log(f"Langfuse: {'켜짐 ' + tracer.base_url if tracer.enabled else '꺼짐 (' + str(tracer.error) + ')'}")

    items = load_items(ROOT, "dev")
    items.sort(key=lambda x: x["review_id"])
    if args.limit:
        items = items[:args.limit]
    gold_path = ROOT / "labels" / "dev_v1_labels.csv"
    gold = load_labels(gold_path)
    ids = [x["review_id"] for x in items]
    log(f"개발셋 {len(ids)}건 · 정답 {gold_path.name}")

    prompts = {v: build_prompt(ROOT, v) for v in VERSIONS}
    (ROOT / "prompts").mkdir(exist_ok=True)
    for v, p in prompts.items():
        (ROOT / "prompts" / f"{v}.txt").write_text(p["system"] + "\n", encoding="utf-8")
        log(f"{v} sha256={p['sha256'][:12]} ({len(p['system'])}자)")

    run_dir = ROOT / "runs" / run_id
    res = {}
    for v in VERSIONS:
        recs = []
        for i, it in enumerate(items, 1):
            r = classify_one(client, prompts[v], it["review_id"], it["review"], run_id=run_id,
                             split="dev", tracer=tracer, gold=gold[it["review_id"]])
            recs.append(r)
            log(f"  {v} {i:>2}/{len(items)} {r['review_id']} {r['status']:<14} labels={';'.join(r['labels']) or '-'} "
                f"conf={r['confidence']:.2f} gold={';'.join(sorted(gold[it['review_id']])) or '-'} "
                f"{r['latency_ms']/1000:.1f}s{' ERR=' + r['error_code'] if r['error_code'] else ''}")
        write_jsonl(run_dir / v / "trace.jsonl", recs)
        pred = {r["review_id"]: set(r["labels"]) for r in recs}  # 형식 실패는 빈 예측(놓침)으로 센다
        ev = evaluate(gold, pred, ids)
        summ = {t: summarize(recs, gold, t) for t in THRESHOLDS}
        res[v] = {"eval": ev, "summary": summ, "confidence_bins": confidence_bins(recs, gold), "recs": recs}
        s = summ[0.6]
        log(f"{v}: macro-F1 {ev['macro_f1']:.3f} ({','.join(ev['judgeable_types'])}) · 완전 일치 {ev['exact_match']:.2f} · "
            f"형식 통과 {s['schema_pass_rate']:.2f} (첫 응답 {s['first_try_schema_pass_rate']:.2f}) · 근거 원문 일치 {s['evidence_verbatim_rate']:.2f} · "
            f"p50 {s['latency_ms_p50']/1000:.1f}s · 토큰 {s['input_tokens']}/{s['output_tokens']}")
        for t in THRESHOLDS:
            log(f"    기준 {t}: 검토 대기 {summ[t]['review_queue_ratio']:.2f} · 자동 확정 오류율 {f3(summ[t]['auto_confirmed_error_rate'])} · 사유 {summ[t]['pending_reasons']}")
    tracer.flush()

    chosen = pick_prompt(res)
    thr, within = pick_threshold(res[chosen]["summary"])
    log(f"선택: {chosen} · 확신 기준 {thr}{'' if within else ' (검토 대기 20% 이하인 값이 없음)'}")

    finished = datetime.now(timezone.utc)
    manifest = {
        "run_id": run_id, "step": 9, "split": "dev", "n": len(ids), "smoke": bool(args.limit),
        "started_at": started.isoformat(timespec="seconds"), "finished_at": finished.isoformat(timespec="seconds"),
        "wall_seconds": round((finished - started).total_seconds(), 1),
        "python": platform.python_version(), "platform": platform.platform(),
        "model": info, "options": client.options,
        "prompts": {v: {"sha256": p["sha256"], "chars": len(p["system"])} for v, p in prompts.items()},
        "guide_version": prompts["cls-v1"]["guide_version"],
        "inputs": {"dev_ids": sha(ROOT / "data" / "splits" / "dev_v1_ids.csv"), "dev_labels": sha(gold_path),
                   "types": sha(ROOT / "config" / "types.json"),
                   "type_definition": sha(ROOT / "docs" / f"type_definition_{prompts['cls-v1']['guide_version']}.md")},
        "code": {p: sha(ROOT / p) for p in ["src/reviewtrace/prompts.py", "src/reviewtrace/classify.py",
                                            "src/reviewtrace/ollama_client.py", "src/reviewtrace/tracing.py",
                                            "scripts/step09_dev_compare.py"]},
        "langfuse": {"enabled": tracer.enabled, "error": tracer.error, "base_url": tracer.base_url},
        "rules": {"thresholds": THRESHOLDS, "review_queue_max": QUEUE_MAX, "prompt_tie_margin": TIE_MARGIN},
        "cost": {"api_usd": 0.0, "note": "로컬 모델이라 API 비용 없음. 시간·토큰으로 기록한다"},
    }
    metrics = {v: {"eval": r["eval"], "summary": {str(t): s for t, s in r["summary"].items()},
                   "confidence_bins": r["confidence_bins"]} for v, r in res.items()}
    metrics["chosen"] = {"prompt_version": chosen, "threshold": thr, "queue_rule_met": within}
    if args.limit:
        (run_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        (run_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"점검 실행(--limit)이라 결과를 고정하지 않는다. runs/{run_id}/ 에만 남겼다.")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "step09_run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "step09_dev_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    for v, r in res.items():
        write_pred(OUT / f"pred_dev_{v}.csv", r["recs"])
    frozen = {"frozen_at": finished.isoformat(timespec="seconds"), "from_run": run_id,
              "provider": "ollama", "model": info["model"], "model_digest": info["digest"],
              "options": client.options, "prompt_version": chosen,
              "prompt_sha256": prompts[chosen]["sha256"], "guide_version": prompts[chosen]["guide_version"],
              "confidence_threshold": thr, "max_input_chars": 6000, "schema_retries": 2}
    (ROOT / "config" / "llm_v1.json").write_text(json.dumps(frozen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(manifest, res, chosen, thr, within)
    log("완료: config/llm_v1.json, data/llm/, docs/llm_dev_report.md")


def f3(x):
    return "—" if x is None else f"{x:.3f}"


def write_report(m, res, chosen, thr, within):
    L = ["# LLM 분류 개발셋 비교 (9단계)", "",
         f"- 실행 {m['run_id']} · 개발셋 {m['n']}건 · 모델 {m['model']['model']} ({m['model']['parameter_size']}, {m['model']['quantization']}, Ollama {m['model']['ollama_version']})",
         f"- 설정 temperature {m['options']['temperature']}, seed {m['options']['seed']}, num_ctx {m['options']['num_ctx']}, num_predict {m['options']['num_predict']}",
         f"- 걸린 시간 {m['wall_seconds']/60:.1f}분 · API 비용 0원(로컬) · Langfuse {'기록함' if m['langfuse']['enabled'] else '안 함 (' + str(m['langfuse']['error']) + ')'}",
         "- 바꾼 것은 프롬프트 하나다. cls-v2 = cls-v1 + 유형별 경계 + 정의서 3절 합성 사례 (개발셋 리뷰는 프롬프트에 넣지 않았다).",
         "- 형식 실패(3번 연속)는 빈 예측으로 세어 macro-F1 에 그대로 반영했다.", "",
         "## 1. 프롬프트 비교 (확신 기준 0.6 기준 운영 지표)", "",
         "| 프롬프트 | macro-F1 | 완전 일치 | 형식 통과 | 첫 응답 통과 | 근거 원문 일치 | 실패 | 지연 p50 | 지연 p95 | 입력/출력 토큰 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for v, r in res.items():
        s, e = r["summary"][0.6], r["eval"]
        L.append(f"| {v}{' ✔' if v == chosen else ''} | {f3(e['macro_f1'])} | {f3(e['exact_match'])} | {f3(s['schema_pass_rate'])} | "
                 f"{f3(s['first_try_schema_pass_rate'])} | {f3(s['evidence_verbatim_rate'])} | {s['failed']} | "
                 f"{s['latency_ms_p50']/1000:.1f}s | {s['latency_ms_p95']/1000:.1f}s | {s['input_tokens']:,}/{s['output_tokens']:,} |")
    e1 = res["cls-v1"]["eval"]
    L += ["", f"판정 가능 유형(지지도 ≥5): {', '.join(e1['judgeable_types'])}. 기준선과 같은 분모 규칙이다.", "",
          "## 2. 유형별 F1", "", "| 유형 | 지지도 | " + " | ".join(res) + " |", "|---|---|" + "---|" * len(res)]
    for t in e1["per_type"]:
        L.append(f"| {t} | {e1['per_type'][t]['support']} | " +
                 " | ".join(f"{r['eval']['per_type'][t]['f1']:.3f} (예측 {r['eval']['per_type'][t]['predicted']})" for r in res.values()) + " |")
    L += ["", f"## 3. 확신 기준 ({chosen})", "",
          "| 기준 | 자동 확정 | 검토 대기 | 검토 대기 비율 | 자동 확정 오류율 | 사유: 낮은 확신 / 반어 의심 / 근거 불일치 |",
          "|---|---|---|---|---|---|"]
    for t in THRESHOLDS:
        s = res[chosen]["summary"][t]
        L.append(f"| {t}{' ✔' if t == thr else ''} | {s['status_counts'].get('auto_confirmed', 0)} | {s['status_counts'].get('pending_review', 0)} | "
                 f"{s['review_queue_ratio']:.2f} | {f3(s['auto_confirmed_error_rate'])} | "
                 f"{s['pending_reasons']['low_confidence']} / {s['pending_reasons']['sarcasm_suspected']} / {s['pending_reasons']['evidence_not_verbatim']} |")
    L += ["", "검토 대기는 confidence < 기준, 반어 의심, 근거가 원문에 없음 중 하나다. 오류는 정답과 완전 일치하지 않는 경우다.",
          "" if within else "**검토 대기 20% 이하인 기준이 없어 검토 대기가 가장 적은 값을 골랐다.**", "",
          f"## 4. 자기 보고 confidence 는 믿을 만한가 ({chosen})", "",
          "| confidence 구간 | 건수 | 실제 완전 일치율 |", "|---|---|---|"]
    for b in res[chosen]["confidence_bins"]:
        L.append(f"| {b['bin']} | {b['n']} | {f3(b['exact_match'])} |")
    L += ["", "구간이 높을수록 일치율이 높아야 confidence 로 검토 대기를 나누는 근거가 된다. 50건이라 구간별 건수가 작다.", "",
          "## 5. 고정한 값", "",
          f"- 프롬프트 {chosen} (sha256 {m['prompts'][chosen]['sha256'][:12]}), 확신 기준 {thr} → `config/llm_v1.json`",
          f"- 선택 규칙(실행 전에 정함): cls-v2 가 macro-F1 을 {TIE_MARGIN} 이상 올리지 못하면 단순한 cls-v1. 기준은 검토 대기 ≤{QUEUE_MAX:.0%} 중 자동 확정 오류율 최소.",
          "- 개발셋 50건 결과라 시험셋 성능을 뜻하지 않는다. H1 판정은 14단계에서 시험셋으로 한 번 한다.", ""]
    (ROOT / "docs" / "llm_dev_report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log("ERROR\n" + traceback.format_exc())
        raise
