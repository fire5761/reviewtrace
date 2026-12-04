"""9단계: 개발셋에서 분류 프롬프트·확신 기준을 고른다.  python scripts/step09_dev_compare.py

순서 (기획서 A4·B3, 미리 정한 규칙):
 1) 모델 하나(로컬 Ollama)·같은 설정으로 cls-v1, cls-v2 를 개발셋 50건에 돌린다. 모델 안에서 바꾼 것은 프롬프트 하나.
    모델 후보마다 --model 로 한 번씩 돌린다. 설정(temperature·seed·num_ctx·num_predict)은 모델 사이에 같다.
 2) 프롬프트 선택(모델마다): 개발셋 macro-F1(판정 가능 유형)이 높은 쪽. 단 cls-v2 가 cls-v1 보다
    0.02 이상 높지 않으면 더 단순한 cls-v1 을 고른다.
 3) 모델 선택: 각 모델이 고른 프롬프트의 macro-F1 이 가장 높은 모델. 1위와 0.02 미만 차이면
    지연 p50 이 짧은 모델을 고른다.
 4) 확신 기준(고른 모델·프롬프트): 0.5·0.6·0.7 중 검토 대기 비율 ≤ 20%(B3)인 값에서 자동 확정 오류율이 가장 낮은 값.
    같으면 낮은 기준. 20% 이하가 없으면 검토 대기가 가장 적은 값을 고르고 표시한다.
 5) 고른 값은 config/llm_v1.json 에 고정한다. 시험셋은 이 단계에서 쓰지 않는다.

옵션: --model 이름  --limit N(앞 N건만, 점검용·결과 고정 안 함)  --no-langfuse
      --report-only (모델을 부르지 않고 data/llm/dev_*/ 의 결과로 선택·보고서만 다시 만든다)
결과(저장소): data/llm/dev_<모델>/{manifest,metrics}.json·pred_<프롬프트>.csv, prompts/*.txt,
             config/llm_v1.json, docs/llm_dev_report.md, logs/step09_<모델>.log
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
from reviewtrace.evaluate import bootstrap_diff, evaluate, load_labels  # noqa: E402
from reviewtrace.labeling import load_items  # noqa: E402
from reviewtrace.ollama_client import OllamaClient, ProviderError  # noqa: E402
from reviewtrace.prompts import VERSIONS, build_prompt  # noqa: E402
from reviewtrace.tracing import Tracer, read_env  # noqa: E402

THRESHOLDS = (0.5, 0.6, 0.7)
QUEUE_MAX = 0.20
GUIDE_VERSION = "v0.1"  # 9단계는 정의서 v0.1 로 비교·고정했다(11단계에서 v0.2 로 개정)
TIE_MARGIN = 0.02
OUT = ROOT / "data" / "llm"
lines = []
LOG = {"path": ROOT / "logs" / "step09.log"}


def log(m):
    print(m, flush=True)
    lines.append(str(m))
    LOG["path"].parent.mkdir(exist_ok=True)
    LOG["path"].write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def tag(model: str) -> str:
    return model.replace(":", "-").replace("/", "-")


def dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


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


def pick_model(cands: dict) -> str:
    """cands: 모델 → {"f1", "p50"}. 1위와 TIE_MARGIN 미만 차이인 모델 중 지연이 짧은 모델."""
    best = max(c["f1"] for c in cands.values())
    close = [m for m, c in cands.items() if best - c["f1"] < TIE_MARGIN]
    return min(close, key=lambda m: (cands[m]["p50"], m))


def write_pred(path: Path, recs: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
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
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    if not args.report_only:
        LOG["path"] = ROOT / "logs" / f"step09_{tag(args.model)}{'_smoke' if args.limit else ''}.log"
        if not run_model(args):
            return
    else:
        LOG["path"] = ROOT / "logs" / "step09_select.log"
    if not args.limit:
        select_and_report()


def run_model(args) -> bool:
    started = datetime.now(timezone.utc)
    run_id = "s09-" + started.strftime("%Y%m%dT%H%M%SZ") + ("-smoke" if args.limit else "")
    log(f"run_id={run_id}")

    client = OllamaClient(args.model)
    try:
        info = client.probe()
    except ProviderError as e:
        log(f"STOP Ollama 에 연결하지 못했거나 모델이 없다 ({e.code}). Ollama 앱과 'ollama list' 를 확인한다.")
        return False
    log(f"Ollama {info['ollama_version']} · {info['model']} · {info['parameter_size']} {info['quantization']} · "
        f"digest {str(info['digest'])[:12]} · 기능 {','.join(info['capabilities'])}")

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

    prompts = {v: build_prompt(ROOT, v, GUIDE_VERSION) for v in VERSIONS}
    for v, p in prompts.items():
        (ROOT / "prompts").mkdir(exist_ok=True)
        (ROOT / "prompts" / f"{v}.txt").write_text(p["system"] + "\n", encoding="utf-8", newline="\n")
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
        res[v] = {"eval": ev, "summary": {str(t): x for t, x in summ.items()},
                  "confidence_bins": confidence_bins(recs, gold), "recs": recs}
        s = summ[0.6]
        log(f"{v}: macro-F1 {ev['macro_f1']:.3f} ({','.join(ev['judgeable_types'])}) · 완전 일치 {ev['exact_match']:.2f} · "
            f"형식 통과 {s['schema_pass_rate']:.2f} (첫 응답 {s['first_try_schema_pass_rate']:.2f}) · 근거 원문 일치 {s['evidence_verbatim_rate']:.2f} · "
            f"p50 {s['latency_ms_p50']/1000:.1f}s · 토큰 {s['input_tokens']}/{s['output_tokens']}")
        for t in THRESHOLDS:
            log(f"    기준 {t}: 검토 대기 {summ[t]['review_queue_ratio']:.2f} · 자동 확정 오류율 {f3(summ[t]['auto_confirmed_error_rate'])} · 사유 {summ[t]['pending_reasons']}")
    tracer.flush()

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
        "rules": {"thresholds": THRESHOLDS, "review_queue_max": QUEUE_MAX, "tie_margin": TIE_MARGIN},
        "cost": {"api_usd": 0.0, "note": "로컬 모델이라 API 비용 없음. 시간·토큰으로 기록한다"},
    }
    metrics = {v: {k: r[k] for k in ("eval", "summary", "confidence_bins")} for v, r in res.items()}
    if args.limit:
        dump(run_dir / "manifest.json", manifest)
        dump(run_dir / "metrics.json", metrics)
        log(f"점검 실행(--limit)이라 결과를 고정하지 않는다. runs/{run_id}/ 에만 남겼다.")
        return False
    d = OUT / f"dev_{tag(info['model'])}"
    dump(d / "manifest.json", manifest)
    dump(d / "metrics.json", metrics)
    for v, r in res.items():
        write_pred(d / f"pred_{v}.csv", r["recs"])
    log(f"저장: {d.relative_to(ROOT)}")
    return True


def load_results() -> dict:
    out = {}
    for d in sorted(OUT.glob("dev_*")):
        if (d / "metrics.json").exists() and (d / "manifest.json").exists():
            m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
            out[m["model"]["model"]] = {"manifest": m,
                                        "metrics": json.loads((d / "metrics.json").read_text(encoding="utf-8"))}
    return out


def select_and_report() -> None:
    results = load_results()
    if not results:
        log("STOP data/llm/dev_*/ 에 결과가 없다")
        return
    cands = {}
    for model, r in results.items():
        pv = pick_prompt(r["metrics"])
        cands[model] = {"prompt": pv, "f1": r["metrics"][pv]["eval"]["macro_f1"],
                        "p50": r["metrics"][pv]["summary"]["0.6"]["latency_ms_p50"]}
        log(f"{model}: 프롬프트 {pv} · macro-F1 {cands[model]['f1']:.3f} · p50 {cands[model]['p50']/1000:.1f}s")
    model = pick_model(cands)
    pv = cands[model]["prompt"]
    summ = {float(t): s for t, s in results[model]["metrics"][pv]["summary"].items()}
    thr, within = pick_threshold(summ)
    log(f"선택: {model} · {pv} · 확신 기준 {thr}{'' if within else ' (검토 대기 20% 이하인 값이 없음)'}")
    m = results[model]["manifest"]
    frozen = {"frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "from_run": m["run_id"],
              "provider": "ollama", "model": model, "model_digest": m["model"]["digest"],
              "options": m["options"], "prompt_version": pv,
              "prompt_sha256": m["prompts"][pv]["sha256"], "guide_version": m["guide_version"],
              "confidence_threshold": thr, "queue_rule_met": within,
              "max_input_chars": 6000, "schema_retries": 2,
              "candidates": {k: {"prompt": c["prompt"], "dev_macro_f1": c["f1"]} for k, c in cands.items()}}
    dump(ROOT / "config" / "llm_v1.json", frozen)
    write_report(results, cands, model, pv, thr, within)
    log("완료: config/llm_v1.json, docs/llm_dev_report.md")


def read_pred(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return {r["review_id"]: set(r["labels"].split(";")) - {""} for r in csv.DictReader(f)}


def uncertainty(results, model, pv, jt):
    gold = load_labels(ROOT / "labels" / "dev_v1_labels.csv")
    ids = sorted(gold)
    pred = lambda m, v: read_pred(OUT / f"dev_{tag(m)}" / f"pred_{v}.csv")  # noqa: E731
    mine = pred(model, pv)
    out = []
    for m in results:
        for v in VERSIONS:
            if (m, v) != (model, pv):
                out.append((f"{m} {v}", bootstrap_diff(gold, mine, pred(m, v), ids, jt)))
    for b in ("A", "B"):
        p = ROOT / "data" / "baseline" / f"pred_{b}_dev.csv"
        if p.exists():
            out.append((f"기준선 {b}", bootstrap_diff(gold, mine, read_pred(p), ids, jt)))
    return out


def f3(x):
    return "—" if x is None else f"{x:.3f}"


def write_report(results, cands, model, pv, thr, within):
    any_m = next(iter(results.values()))["manifest"]
    o = any_m["options"]
    L = ["# LLM 분류 개발셋 비교 (9단계)", "",
         f"- 개발셋 {any_m['n']}건 · 로컬 Ollama · 설정(모든 모델 같음) temperature {o['temperature']}, seed {o['seed']}, "
         f"num_ctx {o['num_ctx']}, num_predict {o['num_predict']} · API 비용 0원",
         "- 모델 안에서 바꾼 것은 프롬프트 하나다. cls-v2 = cls-v1 + 유형별 경계 + 정의서 3절 합성 사례 (개발셋 리뷰는 프롬프트에 넣지 않았다).",
         "- 형식 실패(3번 연속)는 빈 예측으로 세어 macro-F1 에 그대로 반영했다.", "",
         "## 1. 모델·프롬프트 비교 (운영 지표는 확신 기준 0.6 기준)", "",
         "| 모델 | 프롬프트 | macro-F1 | 완전 일치 | 형식 통과 | 첫 응답 통과 | 근거 원문 일치 | 실패 | 지연 p50 | 지연 p95 | 입력/출력 토큰 | 실행 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for mdl, r in results.items():
        mm = r["manifest"]
        for v in VERSIONS:
            s, e = r["metrics"][v]["summary"]["0.6"], r["metrics"][v]["eval"]
            mark = " ✔" if (mdl == model and v == pv) else (" (모델 내 선택)" if v == cands[mdl]["prompt"] else "")
            L.append(f"| {mdl} ({mm['model']['parameter_size']} {mm['model']['quantization']}) | {v}{mark} | {f3(e['macro_f1'])} | {f3(e['exact_match'])} | "
                     f"{f3(s['schema_pass_rate'])} | {f3(s['first_try_schema_pass_rate'])} | {f3(s['evidence_verbatim_rate'])} | {s['failed']} | "
                     f"{s['latency_ms_p50']/1000:.1f}s | {s['latency_ms_p95']/1000:.1f}s | {s['input_tokens']:,}/{s['output_tokens']:,} | "
                     f"{mm['run_id']} ({mm['wall_seconds']/60:.1f}분) |")
    e1 = results[model]["metrics"]["cls-v1"]["eval"]
    L += ["", f"판정 가능 유형(지지도 ≥5): {', '.join(e1['judgeable_types'])}. 기준선과 같은 분모 규칙이다.", "",
          "## 2. 유형별 F1 (괄호는 예측 건수)", ""]
    cols = [(mdl, v) for mdl in results for v in VERSIONS]
    L += ["| 유형 | 지지도 | " + " | ".join(f"{mdl} {v}" for mdl, v in cols) + " |", "|---|---|" + "---|" * len(cols)]
    for t in e1["per_type"]:
        L.append(f"| {t} | {e1['per_type'][t]['support']} | " + " | ".join(
            f"{results[mdl]['metrics'][v]['eval']['per_type'][t]['f1']:.3f} ({results[mdl]['metrics'][v]['eval']['per_type'][t]['predicted']})"
            for mdl, v in cols) + " |")
    sel = results[model]["metrics"][pv]
    L += ["", f"## 3. 확신 기준 ({model} · {pv})", "",
          "| 기준 | 자동 확정 | 검토 대기 | 검토 대기 비율 | 자동 확정 오류율 | 사유: 낮은 확신 / 반어 의심 / 근거 불일치 |",
          "|---|---|---|---|---|---|"]
    for t in THRESHOLDS:
        s = sel["summary"][str(t)]
        pr = s["pending_reasons"]
        L.append(f"| {t}{' ✔' if t == thr else ''} | {s['status_counts'].get('auto_confirmed', 0)} | {s['status_counts'].get('pending_review', 0)} | "
                 f"{s['review_queue_ratio']:.2f} | {f3(s['auto_confirmed_error_rate'])} | "
                 f"{pr['low_confidence']} / {pr['sarcasm_suspected']} / {pr['evidence_not_verbatim']} |")
    L += ["", "검토 대기는 confidence < 기준, 반어 의심, 근거가 원문에 없음 중 하나다(한 건에 사유가 여럿일 수 있다). 오류는 정답과 완전 일치하지 않는 경우다.",
          "" if within else "**검토 대기 20% 이하인 기준이 없어 검토 대기가 가장 적은 값을 골랐다.**", "",
          "## 4. 자기 보고 confidence 는 믿을 만한가", "",
          "| confidence 구간 | " + " | ".join(f"{mdl} {cands[mdl]['prompt']} 건수 / 완전 일치율" for mdl in results) + " |",
          "|---|" + "---|" * len(results)]
    for i, b in enumerate(sel["confidence_bins"]):
        L.append(f"| {b['bin']} | " + " | ".join(
            f"{results[mdl]['metrics'][cands[mdl]['prompt']]['confidence_bins'][i]['n']} / {f3(results[mdl]['metrics'][cands[mdl]['prompt']]['confidence_bins'][i]['exact_match'])}"
            for mdl in results) + " |")
    L += ["", "구간이 높을수록 일치율이 높아야 confidence 로 검토 대기를 나누는 근거가 된다. 50건이라 구간별 건수가 작다.", "",
          "## 5. 차이는 믿을 만한가 (개발셋 부트스트랩 95% 구간)", "",
          f"| 비교 (선택한 {model} {pv} − 상대) | macro-F1 차이 | 95% 구간 |", "|---|---|---|"]
    for name, d in uncertainty(results, model, pv, e1["judgeable_types"]):
        L.append(f"| {name} | {d['diff']:+.3f} | [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] |")
    L += ["", "구간이 0을 포함하면 50건으로는 차이를 확신할 수 없다는 뜻이다. 기준선 A는 개발셋에서 min_hits 를 골랐으므로 개발셋 점수가 유리하다.", "",
          "## 6. 고정한 값", "",
          f"- 모델 {model} · 프롬프트 {pv} (sha256 {results[model]['manifest']['prompts'][pv]['sha256'][:12]}) · 확신 기준 {thr} → `config/llm_v1.json`",
          f"- 선택 규칙(실행 전에 정함): 모델마다 cls-v2 가 macro-F1 을 {TIE_MARGIN} 이상 올리지 못하면 cls-v1. "
          f"모델은 macro-F1 1위와 {TIE_MARGIN} 미만 차이면 지연이 짧은 쪽. 기준은 검토 대기 ≤{QUEUE_MAX:.0%} 중 자동 확정 오류율 최소.",
          "- 개발셋 50건 결과라 시험셋 성능을 뜻하지 않는다. H1 판정은 14단계에서 시험셋으로 한 번 한다.", ""]
    (ROOT / "docs" / "llm_dev_report.md").write_text("\n".join(L), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log("ERROR\n" + traceback.format_exc())
        raise
