"""14주차: 프롬프트 v3(정의서 v0.2) 실험.  python scripts/w14_prompt_v3.py

계획과 판정 기준은 docs/prompt_v3_plan.md 에 실행 전에 고정했다.
1) 새 확인셋 eval-v2 정답(labels/eval_v2_labels.csv)을 해시로 고정한다(처음 실행 때). 다르면 멈춘다.
2) LLM v3(cls-v3 · 정의서 v0.2)로 100건을 분류한다. 모델·설정은 운영 고정본(config/llm_v1.json)과 같다.
   trace 는 runs/w14-cls-v3/trace.jsonl(PC) 에 남고, 멈추면 다시 실행해 이어 간다.
3) A 키워드 · LLM v1(10단계 배치 예측) · LLM v3 를 같은 정답으로 채점하고 미리 정한 기준으로 판정한다.
결과: data/eval/holdout_v2.json, data/llm/holdout_cls-v3/pred.csv(원문 없음), docs/prompt_v3_report.md,
      logs/w14_prompt_v3.log
"""
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reviewtrace.batch import append_trace, load_batch_items, read_trace  # noqa: E402
from reviewtrace.classify import classify_one, summarize  # noqa: E402
from reviewtrace.evaluate import TYPES9, bootstrap_diff, evaluate, judgeable, load_labels  # noqa: E402
from reviewtrace.h1 import holdout_v3_verdict  # noqa: E402
from reviewtrace.ollama_client import OllamaClient  # noqa: E402
from reviewtrace.prompts import build_prompt  # noqa: E402
from reviewtrace.tracing import Tracer, read_env  # noqa: E402

RUN_ID = "w14-cls-v3"
IDS = ROOT / "data" / "splits" / "eval_v2_ids.csv"
GOLD = ROOT / "labels" / "eval_v2_labels.csv"
FREEZE = ROOT / "data" / "eval" / "holdout_v2_freeze.json"
TYPES10 = TYPES9 + ["T10"]


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def gold_sha() -> str:
    return hashlib.sha256(GOLD.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def freeze_gold(ids: list[str]) -> dict:
    rows = list(csv.DictReader(GOLD.open(encoding="utf-8")))
    got = {r["review_id"] for r in rows}
    if got != set(ids):
        sys.exit(f"STOP 정답이 확인셋 100건과 다르다 (라벨 {len(got)}건, 빠짐 {len(set(ids) - got)}건)")
    bad = [r["review_id"] for r in rows if r["guide_version"] != "v0.2"]
    if bad:
        sys.exit(f"STOP 정의서 v0.2 가 아닌 라벨 {len(bad)}건")
    sha = gold_sha()
    if FREEZE.exists():
        fz = json.loads(FREEZE.read_text(encoding="utf-8"))
        if fz["sha256"] != sha:
            sys.exit("STOP 정답 파일이 고정본과 다르다 (예측을 본 뒤 정답을 바꾸지 않는다)")
        return fz
    fz = {"frozen_at": now(), "sha256": sha, "n": len(rows), "guide_version": "v0.2",
          "note": "LLM v3 예측 전에 고정. 이후 정답을 바꾸면 이 실험은 무효로 기록한다"}
    FREEZE.parent.mkdir(parents=True, exist_ok=True)
    FREEZE.write_text(json.dumps(fz, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return fz


def read_csv(p: Path) -> list[dict]:
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def run_v3(ids: list[str], cfg: dict) -> list[dict]:
    items = {it["review_id"]: it for it in load_batch_items(ROOT)[0]}
    prompt = build_prompt(ROOT, "cls-v3", "v0.2")
    client = OllamaClient(cfg["model"], options=dict(cfg["options"]), timeout=180)
    tracer = Tracer(read_env(ROOT / ".env"), environment="experiment", release=RUN_ID)
    trace = ROOT / "runs" / RUN_ID / "trace.jsonl"
    trace.parent.mkdir(parents=True, exist_ok=True)
    done = read_trace(trace)
    todo = [i for i in ids if i not in done or done[i]["error_code"] and done[i]["error_code"].startswith("provider_")]
    print(f"LLM v3 분류 {len(todo)}건 (이미 {len(ids) - len(todo)}건) · 프롬프트 {prompt['sha256'][:12]}")
    with trace.open("a", encoding="utf-8", newline="\n") as f:
        for k, rid in enumerate(todo, 1):
            rec = classify_one(client, prompt, rid, items[rid]["review"], run_id=RUN_ID, split="holdout",
                               threshold=cfg["confidence_threshold"], tracer=tracer if tracer.enabled else None)
            append_trace(f, rec)
            done[rid] = rec
            if k % 10 == 0 or k == len(todo):
                print(f"  {k}/{len(todo)}")
    tracer.flush()
    return [done[i] for i in ids]


def main():
    cfg = json.loads((ROOT / "config" / "llm_v1.json").read_text(encoding="utf-8"))
    meta = read_csv(IDS)
    ids = [r["review_id"] for r in meta]
    fz = freeze_gold(ids)
    gold = {k: v for k, v in load_labels(GOLD).items() if k in set(ids)}

    kw = {r["review_id"]: set(r["labels"].split(";")) - {""} for r in read_csv(ROOT / "data" / "agg" / "pred_kw_v1.csv")}
    batch = sorted(d for d in (ROOT / "data" / "llm").glob("batch_*") if (d / "pred.csv").exists())[-1]
    v1 = {r["review_id"]: (set(r["labels"].split(";")) - {""}) if r["status"] != "failed" else set()
          for r in read_csv(batch / "pred.csv")}
    missing = [i for i in ids if i not in kw or i not in v1]
    if missing:
        sys.exit(f"STOP 기존 예측이 없는 리뷰 {len(missing)}건")

    started = now()
    recs = run_v3(ids, cfg)
    v3 = {r["review_id"]: set(r["labels"]) if r["schema_ok"] else set() for r in recs}
    s3 = summarize(recs, None, cfg["confidence_threshold"])

    jt = judgeable(gold, ids)
    res = {"A 키워드": evaluate(gold, kw, ids, jt), "LLM v1 (cls-v2·v0.1)": evaluate(gold, v1, ids, jt),
           "LLM v3 (cls-v3·v0.2)": evaluate(gold, v3, ids, jt)}
    diffs = {"v3 − A": bootstrap_diff(gold, v3, kw, ids, jt), "v3 − v1": bootstrap_diff(gold, v3, v1, ids, jt),
             "v1 − A": bootstrap_diff(gold, v1, kw, ids, jt)}
    m3, mA, m1 = (res[k]["macro_f1"] for k in ("LLM v3 (cls-v3·v0.2)", "A 키워드", "LLM v1 (cls-v2·v0.1)"))
    t06 = res["LLM v3 (cls-v3·v0.2)"]["per_type"]["T06"]
    verdict = holdout_v3_verdict(m3, mA, m1, t06["predicted"], t06["support"], s3["schema_pass_rate"])

    out = {"generated_at": now(), "plan": "docs/prompt_v3_plan.md", "gold_freeze": fz, "v3_started_at": started,
           "n": len(ids), "by_period": {p: sum(1 for r in meta if r["period"] == p) for p in ("A", "B")},
           "judgeable_types": jt, "prompt_v3_sha256": recs[0]["prompt_sha256"] if recs else None,
           "model": cfg["model"], "options": cfg["options"], "batch_run_for_v1": batch.name,
           "results": res, "diffs": diffs, "verdict": verdict,
           "v3_run": {k: s3[k] for k in ("schema_pass_rate", "evidence_verbatim_rate", "failed", "error_codes",
                                         "latency_ms_p50", "latency_ms_p95", "input_tokens", "output_tokens")},
           "gold_counts": {t: sum(1 for i in ids if t in gold[i]) for t in TYPES10},
           "gold_empty": sum(1 for i in ids if not gold[i])}
    (ROOT / "data" / "eval" / "holdout_v2.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                                                            encoding="utf-8", newline="\n")
    pd = ROOT / "data" / "llm" / "holdout_cls-v3"
    pd.mkdir(parents=True, exist_ok=True)
    with (pd / "pred.csv").open("w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["review_id", "labels", "schema_ok", "evidence_ok", "confidence", "error_code", "latency_ms"])
        for r in recs:
            w.writerow([r["review_id"], ";".join(r["labels"]), int(r["schema_ok"]), int(r["evidence_ok"]),
                        r["confidence"], r["error_code"] or "", r["latency_ms"]])
    write_report(out)
    line = (f"holdout n={len(ids)} judgeable={jt} A={mA} v1={m1} v3={m3} "
            f"v3-A={diffs['v3 − A']['diff']} {diffs['v3 − A']['ci95']} v3-v1={diffs['v3 − v1']['diff']} "
            f"schema={s3['schema_pass_rate']} verdict={verdict['label']}")
    print(line)
    (ROOT / "logs" / "w14_prompt_v3.log").write_text(line + "\n", encoding="utf-8", newline="\n")
    print("완료: data/eval/holdout_v2.json, docs/prompt_v3_report.md")


def write_report(o):
    names = {t["id"]: t["name"] for t in json.loads((ROOT / "config" / "types.json").read_text(encoding="utf-8"))["types"]}
    res, v = o["results"], o["verdict"]
    keys = list(res)
    L = [f"# 프롬프트 v3 실험 결과 (14주차): {v['label']}", "",
         f"**판정: {v['label']}** — 기준은 실행 전에 `docs/prompt_v3_plan.md` 에 고정했다. {v['note']}.", "",
         f"- 확인셋 eval-v2 {o['n']}건(묶음 A {o['by_period']['A']} · B {o['by_period']['B']}), 정답 정의서 v0.2, "
         f"예측 전 고정(sha {o['gold_freeze']['sha256'][:12]}, {o['gold_freeze']['frozen_at']})",
         f"- 판정 가능 유형(지지도 ≥5): {', '.join(o['judgeable_types']) or '없음'}",
         f"- 모델 {o['model']} · temperature {o['options']['temperature']} · seed {o['options']['seed']} · "
         f"v3 프롬프트 sha {str(o['prompt_v3_sha256'])[:12]} · v1 예측은 {o['batch_run_for_v1']}",
         "", "## 1. 세 방법 비교", "", "| 방법 | macro-F1 | 완전 일치 |", "|---|---|---|"]
    for k in keys:
        L.append(f"| {k} | **{res[k]['macro_f1']:.3f}** | {res[k]['exact_match']:.3f} |")
    L += ["", "| 차이 | 값 | 95% 구간 |", "|---|---|---|"]
    for k, d in o["diffs"].items():
        L.append(f"| {k} | {d['diff']:+.3f} | [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] |")
    L += ["", "## 2. 판정 기준", "", "| 기준 | 결과 |", "|---|---|"]
    lab = {"v3_minus_keyword_ge_0.05": "v3 − A ≥ +0.05", "v3_minus_v1_ge_0.05": "v3 − v1 ≥ +0.05",
           "t06_over_prediction_ok": "T06 예측 ≤ 정답의 2배", "schema_pass_ge_0.99": "형식 통과 ≥ 99%"}
    for k, ok in v["checks"].items():
        L.append(f"| {lab[k]} | {'충족' if ok else '미충족'} |")
    L += ["", "## 3. 유형별 F1 (괄호는 예측 건수)", "", "| 유형 | 정답 | " + " | ".join(keys) + " |",
          "|---|---|" + "---|" * len(keys)]
    for t in TYPES10:
        cells = [f"{res[k]['per_type'][t]['f1']:.2f} ({res[k]['per_type'][t]['predicted']})" for k in keys]
        L.append(f"| {t} {names[t]} | {o['gold_counts'][t]} | " + " | ".join(cells) + " |")
    r3 = o["v3_run"]
    L += ["", "## 4. v3 실행", "",
          f"형식 통과 {r3['schema_pass_rate']:.1%}, 근거 원문 일치 {r3['evidence_verbatim_rate']:.1%}, 분류실패 {r3['failed']}건, "
          f"지연 p50 {r3['latency_ms_p50'] / 1000:.1f}초 · p95 {r3['latency_ms_p95'] / 1000:.1f}초, "
          f"입력 {r3['input_tokens']:,} · 출력 {r3['output_tokens']:,} 토큰. 정답 불만 없음 {o['gold_empty']}건.",
          "", "## 5. 한계", "",
          "- 100건이라 macro-F1 95% 구간이 넓다. 판정 가능 유형이 적으면 한두 유형의 F1 이 평균을 좌우한다.",
          "- 정답자 1인(장민수)이고, 영어 리뷰는 로컬 qwen3:8b 번역을 참고했다(분류 모델과 다른 모델).",
          "- 시험셋 eval-v1 은 다시 쓰지 않았다. 이 확인셋도 이번 실험에 한 번만 쓴다.", ""]
    (ROOT / "docs" / "prompt_v3_report.md").write_text("\n".join(L), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
