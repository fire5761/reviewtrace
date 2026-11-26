"""8단계-2: 기준선 A(키워드)·B(BERTopic) 평가.  python scripts/step08_baselines.py

순서 (기획서 06·A7):
 1) 개발셋에서만 A의 min_hits, B의 theta 를 고른다.
 2) 고른 값과 사전·매핑 파일 해시를 baseline_params.json 에 고정한다.
 3) 시험셋은 한 번만 평가한다. 이미 평가했으면 멈춘다(--reuse 를 주면 '재사용'으로 기록하고 다시 평가).

결과: data/baseline/baseline_params.json, baseline_metrics.json, pred_*.csv, docs/baseline_report.md, logs/step08.log
"""
import csv
import hashlib
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reviewtrace.baseline_bertopic import predict as bt_predict  # noqa: E402
from reviewtrace.baseline_keywords import KeywordClassifier  # noqa: E402
from reviewtrace.collect import read_jsonl  # noqa: E402
from reviewtrace.evaluate import TYPES9, bootstrap_diff, evaluate, judgeable, load_labels  # noqa: E402

B = ROOT / "data" / "baseline"
KW = ROOT / "config" / "keywords_v1.json"
MAP = ROOT / "config" / "bertopic_mapping_v1.json"
lines = []


def log(m):
    print(m, flush=True)
    lines.append(str(m))
    (ROOT / "logs" / "step08.log").write_text("\n".join(lines) + "\n", encoding="utf-8")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def write_pred(path: Path, pred: dict, ids: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["review_id", "labels"])
        for i in ids:
            w.writerow([i, ";".join(sorted(pred.get(i, set())))])


def fmt(x):
    return f"{x:.3f}"


def main():
    reuse = "--reuse" in sys.argv
    runs_path = B / "test_runs.json"
    runs = json.loads(runs_path.read_text(encoding="utf-8")) if runs_path.exists() else []
    if runs and not reuse:
        log(f"STOP 시험셋 기준선 평가는 이미 {len(runs)}번 했다({runs[-1]['at']}). 다시 하려면 --reuse (재사용으로 기록)")
        return

    gold_dev = load_labels(ROOT / "labels" / "dev_v1_labels.csv")
    gold_test = load_labels(ROOT / "labels" / "eval_v1_labels.csv")
    dev_ids, test_ids = list(gold_dev), list(gold_test)
    m = json.loads((ROOT / "data" / "manifest" / "data_manifest.json").read_text(encoding="utf-8"))
    appid = next(g for g in m["games"] if g["role"] == "main")["appid"]
    want = set(dev_ids) | set(test_ids)
    text = {str(r["recommendationid"]): r["review"]
            for r in read_jsonl(ROOT / "data" / "clean" / f"{appid}_negative_clean.jsonl")
            if str(r["recommendationid"]) in want}
    assign = json.loads((B / "bertopic_assign.json").read_text(encoding="utf-8"))
    mapping = json.loads(MAP.read_text(encoding="utf-8"))["mapping"]

    # 1) 개발셋에서만 고른다
    jt_dev = judgeable(gold_dev, dev_ids)
    log(f"개발셋 판정 가능 유형: {jt_dev}")
    cand_a = {}
    for k in (1, 2, 3):
        kc = KeywordClassifier(KW, min_hits=k)
        pred = {i: kc.predict(text[i]) for i in dev_ids}
        cand_a[k] = evaluate(gold_dev, pred, dev_ids, jt_dev)["macro_f1"]
    best_k = max(cand_a, key=lambda k: (cand_a[k], -k))
    cand_b = {}
    for th in (None, 0.01, 0.1, 0.2, 0.3, 0.4, 0.5):
        pred = bt_predict({i: assign[i] for i in dev_ids}, mapping, th)
        cand_b["배정 토픽만" if th is None else str(th)] = evaluate(gold_dev, pred, dev_ids, jt_dev)["macro_f1"]
    best_b = max(cand_b, key=lambda k: (cand_b[k], k == "배정 토픽만"))
    theta = None if best_b == "배정 토픽만" else float(best_b)
    log(f"A min_hits 후보(개발셋 macro-F1): {cand_a} → {best_k}")
    log(f"B theta 후보(개발셋 macro-F1): {cand_b} → {best_b}")

    # 2) 고정
    params = {"fixed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "A": {"dictionary": KW.name, "sha256_16": sha(KW), "min_hits": best_k, "dev_candidates": cand_a},
              "B": {"mapping": MAP.name, "sha256_16": sha(MAP), "theta": theta, "dev_candidates": cand_b,
                    "fit_summary": json.loads((B / "bertopic_fit_summary.json").read_text(encoding="utf-8"))},
              "selection": "개발셋 판정 가능 유형 macro-F1 최대, 같으면 단순한 쪽(min_hits 작게, 배정 토픽만)"}
    (B / "baseline_params.json").write_text(json.dumps(params, ensure_ascii=False, indent=1), encoding="utf-8")

    # 3) 시험셋 1회
    kc = KeywordClassifier(KW, min_hits=best_k)
    preds = {}
    for split, ids, gold in (("dev", dev_ids, gold_dev), ("test", test_ids, gold_test)):
        preds[("A", split)] = {i: kc.predict(text[i]) for i in ids}
        preds[("B", split)] = bt_predict({i: assign[i] for i in ids}, mapping, theta)
        preds[("모두 T03", split)] = {i: {"T03"} for i in ids}
        for name in ("A", "B"):
            write_pred(B / f"pred_{name}_{split}.csv", preds[(name, split)], ids)
    jt = judgeable(gold_test, test_ids)
    res = {name: evaluate(gold_test, preds[(name, "test")], test_ids, jt) for name in ("A", "B", "모두 T03")}
    res_dev = {name: evaluate(gold_dev, preds[(name, "dev")], dev_ids, jt_dev) for name in ("A", "B", "모두 T03")}
    diff = bootstrap_diff(gold_test, preds[("B", "test")], preds[("A", "test")], test_ids, jt)
    runs.append({"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "reuse": bool(runs)})
    runs_path.write_text(json.dumps(runs, ensure_ascii=False, indent=1), encoding="utf-8")
    metrics = {"test": res, "dev": res_dev, "B_minus_A_test": diff, "judgeable_test": jt, "runs": runs}
    (B / "baseline_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")

    rows = ["| 유형 | 지지도 | A F1 | B F1 | 모두 T03 F1 | 판정 |", "|---|---|---|---|---|---|"]
    for t in TYPES9 + ["T10"]:
        p = res["A"]["per_type"][t]
        mark = "기타(평균 제외)" if t == "T10" else ("가능" if t in jt else "판정 불가(지지도 5 미만)")
        rows.append(f"| {t} | {p['support']} | {fmt(p['f1'])} | {fmt(res['B']['per_type'][t]['f1'])} | "
                    f"{fmt(res['모두 T03']['per_type'][t]['f1'])} | {mark} |")
    rep = [
        "# 기준선 지표표 (8단계)", "",
        f"- 작성: {params['fixed_at']} (UTC). 시험셋 평가 횟수: {len(runs)}" + (" — **재사용 포함**" if len(runs) > 1 else ""),
        f"- 시험셋 eval-v1 200건, 정답 labels/eval_v1_labels.csv (유형 정의서 v0.1)",
        f"- A: 키워드 사전 {KW.name} (sha {params['A']['sha256_16']}), min_hits = {best_k} (개발셋에서 고름)",
        f"- B: BERTopic {params['B']['fit_summary']['model']}, 토픽 {params['B']['fit_summary']['n_topics']}개, "
        f"매핑 {MAP.name} (sha {params['B']['sha256_16']}), theta = {best_b} (개발셋에서 고름)",
        "- 참고 행 '모두 T03': 모든 리뷰에 밸런스·난이도만 붙이는 가장 단순한 예측", "",
        "## 요약 (시험셋)", "",
        "| 방법 | macro-F1 (판정 가능 유형) | macro-F1 (9개 전체, 참고) | 완전 일치율 |", "|---|---|---|---|",
        *[f"| {n} | {fmt(res[n]['macro_f1'])} | {fmt(res[n]['macro_f1_all9'])} | {fmt(res[n]['exact_match'])} |"
          for n in ("A", "B", "모두 T03")], "",
        f"- 판정 가능 유형: {', '.join(jt)} / 판정 불가: {', '.join(res['A']['not_judgeable'])}",
        f"- B − A macro-F1: {diff['diff']:+.3f}, 부트스트랩 95% 구간 [{diff['ci95'][0]:+.3f}, {diff['ci95'][1]:+.3f}] (n={diff['n_boot']})",
        "", "## 유형별 F1 (시험셋)", "", *rows, "",
        "## 개발셋 (값 고르기에만 사용)", "",
        f"- 판정 가능 유형: {', '.join(jt_dev)}",
        f"- A min_hits 후보: {cand_a}", f"- B theta 후보: {cand_b}",
        *[f"- {n}: macro-F1 {fmt(res_dev[n]['macro_f1'])}" for n in ("A", "B", "모두 T03")], "",
        "## 해석할 때 주의", "",
        "- 사전 낱말은 유형 정의서 '포함' 칸에서만 가져왔다. 다만 사전을 만든 AI가 7단계 번역 중 시험셋 본문을 읽었으므로, 낱말 선택에 시험셋 정보가 섞였을 가능성을 완전히 배제할 수는 없다.",
        "- 정답은 단일 정답자 라벨이며, 시험셋 라벨 시간·긴 리뷰 재확인 범위의 한계는 decision_log 7단계에 적었다.",
    ]
    (ROOT / "docs" / "baseline_report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    for n in ("A", "B", "모두 T03"):
        log(f"OK 시험셋 {n}: macro-F1 {res[n]['macro_f1']:.3f} (9개 {res[n]['macro_f1_all9']:.3f})")
    log(f"   B−A {diff['diff']:+.3f} [{diff['ci95'][0]:+.3f}, {diff['ci95'][1]:+.3f}]")


try:
    main()
except Exception:
    log("FAIL\n" + traceback.format_exc())
