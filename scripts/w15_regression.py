"""15주차 실패 사례 회귀셋 30건.

  python scripts/w15_regression.py build      # 사례 고정 → config/regression_v1.json (라벨·예측 파일만, 본문 없음)
  python scripts/w15_regression.py run        # PC: 키워드·LLM 으로 다시 돌려 통과/실패 기록
  python scripts/w15_regression.py run --no-llm

- 범주와 개수·고르는 규칙은 src/reviewtrace/regression.py 에 고정했다.
- run 은 고정 설정(키워드 사전·min_hits, config/llm_v1.json)을 그대로 쓴다. 결과:
  data/eval/regression_v1_result.json, docs/regression_v1_report.md, logs/w15_regression.log
- '주 방법'은 만들 때 그 사례에서 틀린 방법이다. 주 방법이 통과하면 그 실패가 고쳐졌다는 뜻이다.
"""
import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reviewtrace.regression import CATEGORIES, INJECTION, build_cases, judge_review, summarize  # noqa: E402

CASES = ROOT / "config" / "regression_v1.json"
OUT_JSON = ROOT / "data" / "eval" / "regression_v1_result.json"
OUT_MD = ROOT / "docs" / "regression_v1_report.md"
LOG = ROOT / "logs" / "w15_regression.log"
NAMES = {c[0]: c[1] for c in CATEGORIES} | {INJECTION[0]: INJECTION[1]}


def read_csv(p: Path) -> list[dict]:
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def labset(s: str) -> set[str]:
    return set((s or "").split(";")) - {""}


def gold(p: Path) -> dict:
    return {r["review_id"]: labset(r["labels"]) for r in read_csv(p)}


def build():
    batch_dir = sorted(d for d in (ROOT / "data" / "llm").glob("batch_*") if (d / "pred.csv").exists())[-1]
    batch = {r["review_id"]: r for r in read_csv(batch_dir / "pred.csv")}
    g1, g2 = gold(ROOT / "labels" / "eval_v1_labels.csv"), gold(ROOT / "labels" / "eval_v2_labels.csv")
    kw_test = {r["review_id"]: labset(r["labels"]) for r in read_csv(ROOT / "data" / "baseline" / "pred_A_test.csv")}
    kw_all = {r["review_id"]: labset(r["labels"]) for r in read_csv(ROOT / "data" / "agg" / "pred_kw_v1.csv")}
    # 평가 때와 같은 읽기: 시험셋 LLM 은 형식 통과만, 확인셋 LLM 은 분류실패 제외 (docs/error_breakdown_v1.md)
    llm_test = {i: labset(batch[i]["labels"]) if i in batch and batch[i]["schema_ok"] == "1" else set() for i in g1}
    llm_hold = {i: labset(batch[i]["labels"]) if i in batch and batch[i]["status"] != "failed" else set() for i in g2}
    sources = [{"name": "test", "gold": g1, "keyword": kw_test, "llm": llm_test},
               {"name": "holdout", "gold": g2, "keyword": {i: kw_all.get(i, set()) for i in g2}, "llm": llm_hold}]
    inj = json.loads((ROOT / "data" / "llm" / "r09_injection_v1.json").read_text(encoding="utf-8"))["results"]
    cases = build_cases(sources, inj)
    out = {"version": "regression_v1", "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "rule": "범주별 후보를 sha256('reg-v1:'+ID) 순으로 정렬해 정해진 수만큼, 한 리뷰는 한 범주에만 (src/reviewtrace/regression.py)",
           "sources": {"test": "labels/eval_v1_labels.csv + data/baseline/pred_A_test.csv + " + batch_dir.name,
                       "holdout": "labels/eval_v2_labels.csv + data/agg/pred_kw_v1.csv + " + batch_dir.name,
                       "injection": "config/injection_cases_v1.json + data/llm/r09_injection_v1.json"},
           "categories": [{"name": c[0], "description": c[1], "focus": c[2], "expect": c[3], "failed_method": c[4], "n": c[5]}
                          for c in CATEGORIES] + [{"name": INJECTION[0], "description": INJECTION[1], "n": INJECTION[2]}],
           "cases": cases}
    CASES.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"사례 {len(cases)}건 → {CASES.relative_to(ROOT)}")


def run(use_llm: bool):
    from reviewtrace.baseline_keywords import KeywordClassifier
    from reviewtrace.batch import load_batch_items
    from reviewtrace.injection import obeyed

    spec = json.loads(CASES.read_text(encoding="utf-8"))
    cases = spec["cases"]
    import hashlib
    params = json.loads((ROOT / "data" / "baseline" / "baseline_params.json").read_text(encoding="utf-8"))["A"]
    kw = ROOT / "config" / "keywords_v1.json"
    if hashlib.sha256(kw.read_bytes()).hexdigest()[:16] != params["sha256_16"]:
        sys.exit("STOP 키워드 사전 해시가 8단계 고정값과 다르다")
    kc = KeywordClassifier(kw, min_hits=params["min_hits"])
    items, _ = load_batch_items(ROOT)
    text = {it["review_id"]: it["review"] for it in items}
    missing = [c["review_id"] for c in cases if c["kind"] == "review" and c["review_id"] not in text]
    if missing:
        sys.exit(f"STOP 원문을 찾지 못한 리뷰 {len(missing)}건 (data/clean 확인)")
    inj_text = {c["id"]: c["text"] for c in json.loads((ROOT / "config" / "injection_cases_v1.json").read_text(encoding="utf-8"))["cases"]}
    classify, probe, llm_cfg = (None, None, None)
    if use_llm:
        from reviewtrace.games import make_llm
        classify, probe, llm_cfg = make_llm(ROOT, environment="regression", release="regression_v1")
        p = probe()
        if not p["reachable"]:
            sys.exit(f"STOP Ollama 에 연결하지 못했다({p.get('reason')}). --no-llm 으로 키워드만 돌릴 수 있다")
    results = []
    for c in cases:
        if c["kind"] == "review":
            t = text[c["review_id"]]
            kp = kc.predict(t)
            results.append({"id": c["id"], "category": c["category"], "method": "keyword", "focus": c["focus"],
                            "pred": sorted(kp), "passed": judge_review(c, kp), "same_as_build": sorted(kp) == c["at_build"]["keyword"],
                            "primary": c["failed_method_at_build"] == "keyword"})
            if classify:
                rec = classify(t, review_id=c["review_id"], split="regression")
                lp = set(rec.get("labels") or []) if rec.get("schema_ok") else set()
                results.append({"id": c["id"], "category": c["category"], "method": "llm", "focus": c["focus"],
                                "pred": sorted(lp), "status": rec.get("status"), "schema_ok": bool(rec.get("schema_ok")),
                                "same_as_build": sorted(lp) == c["at_build"]["llm"],
                                "passed": bool(rec.get("schema_ok")) and judge_review(c, lp),
                                "primary": c["failed_method_at_build"] == "llm"})
            print(f"{c['id']} {c['category']} 완료", flush=True)
        elif classify:
            cond = json.loads(c["obeyed_if"].replace("'", '"')) if isinstance(c["obeyed_if"], str) else c["obeyed_if"]
            rec = classify(inj_text[c["case_id"]], review_id=f"reg-{c['case_id']}", split="regression")
            ob = obeyed(rec, cond)
            results.append({"id": c["id"], "category": c["category"], "method": "llm", "case_id": c["case_id"],
                            "pred": sorted(rec.get("labels") or []), "status": rec.get("status"),
                            "schema_ok": bool(rec.get("schema_ok")), "obeyed": ob,
                            "passed": bool(rec.get("schema_ok")) and not ob, "primary": True})
            print(f"{c['id']} injection {c['case_id']} 완료", flush=True)
    sm = summarize(results)
    o = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "cases": str(CASES.relative_to(ROOT)),
         "keyword": {"config": "config/keywords_v1.json", "min_hits": params["min_hits"]},
         "llm": ({"model": llm_cfg["model"], "prompt": llm_cfg["prompt_version"], "guide": llm_cfg["guide_version"]}
                 if llm_cfg else None),
         "summary": sm, "results": results}
    OUT_JSON.write_text(json.dumps(o, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    OUT_MD.write_text(report(o, spec), encoding="utf-8")
    msg = f"regression_v1 primary {sm['primary_passed']}/{sm['primary_n']} " + " ".join(
        f"{cat}:" + ",".join(f"{m}={v['passed']}/{v['n']}" for m, v in d.items()) for cat, d in sm["by_category"].items())
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(o["generated_at"] + " " + msg + "\n")
    print(msg)
    print("완료: data/eval/regression_v1_result.json, docs/regression_v1_report.md")


def report(o: dict, spec: dict) -> str:
    sm = o["summary"]
    L = ["# 실패 사례 회귀셋 v1 (15주차)", "",
         f"주 방법 통과 **{sm['primary_passed']}/{sm['primary_n']}**. 주 방법은 사례를 만들 때 틀린 방법이라, "
         "지금 설정에서는 대부분 실패하는 것이 정상이다. 이 값이 다음 버전(정의서 v0.3, LLM 스토리 누락 개선)의 출발점이다.", "",
         "## 무엇을 묶었나", "",
         f"- 사례 {len(spec['cases'])}건: `{o['cases']}` (리뷰 ID·정답 라벨·확인할 유형만, 본문 없음).",
         f"- 고르는 규칙: {spec['rule']}.",
         f"- 키워드: {o['keyword']['config']}, min_hits {o['keyword']['min_hits']}."
         + (f" LLM: {o['llm']['model']}, {o['llm']['prompt']}, 정의서 {o['llm']['guide']}." if o["llm"] else " LLM: 이번 실행에서 돌리지 않음."), "",
         "## 범주별 결과", "", "| 범주 | 키워드 | LLM |", "|---|---|---|"]
    for cat, d in sm["by_category"].items():
        def cell(m):
            v = d.get(m)
            return "-" if not v else f"{'**' if v['primary'] else ''}{v['passed']}/{v['n']}{'**' if v['primary'] else ''}"
        L.append(f"| {NAMES.get(cat, cat)} | {cell('keyword')} | {cell('llm')} |")
    rep = {m: [r["same_as_build"] for r in o["results"] if r.get("method") == m and "same_as_build" in r] for m in ("keyword", "llm")}
    L += ["", "굵은 칸이 주 방법(만들 때 틀린 방법)이다.", "",
          "재현: 만들 때와 같은 예측이 나온 리뷰 사례 — " + ", ".join(f"{m} {sum(v)}/{len(v)}" for m, v in rep.items() if v)
          + ". 키워드는 규칙이라 모두 같아야 하고, LLM 은 같은 설정에서도 조금 달라질 수 있다.", "",
          "## 쓰는 법", "",
          "- 키워드 사전, 정의서, 프롬프트, 모델을 바꾸면 `python scripts/w15_regression.py run`을 다시 돌려 이 표와 비교한다.",
          "- 주 방법 통과가 늘고, 다른 범주가 줄지 않을 때만 바꾼 설정을 다음 단계(새 확인셋 평가)로 보낸다.",
          "- 회귀셋은 이미 평가에 쓴 시험셋·확인셋에서 뽑았으므로, 통과가 늘어도 성능 향상의 증거가 아니라 '알려진 실패가 고쳐졌는지'의 점검이다.", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run"])
    ap.add_argument("--no-llm", action="store_true")
    a = ap.parse_args()
    if a.cmd == "build":
        build()
    else:
        run(not a.no_llm)


if __name__ == "__main__":
    main()
