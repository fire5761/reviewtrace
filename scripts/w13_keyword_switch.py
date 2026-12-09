"""13주차-1: 화면 집계를 키워드 기준선(A) + 사람 검토로 바꾼다.  python scripts/w13_keyword_switch.py

14단계 결정(docs/eval_decision_v1.md): LLM 자동 분류는 중단 기준에 걸렸으므로
  - 화면 라벨 = 기준선 A(키워드, 8단계 고정 min_hits). 전부 '사람 검토 전 잠정'(pending_review)
  - 확정 기준 집계 = 사람이 확인·수정한 리뷰만. 자동확정은 만들지 않는다
  - LLM 라벨·근거는 참고값으로만 남긴다
처음 실행할 때 시험셋 200건의 직접 라벨(v0.2 고정본)을 사람 검토 이력으로 넣는다.

입력: data/clean/<appid>_negative_clean.jsonl (PC 에만), 10단계 배치 pred.csv(리뷰 집합·기간)
결과: data/agg/pred_kw_v1.csv(원문 없음), data/agg/reviewtrace_v2.duckdb(PC 에만),
      data/agg/agg_v2.json, docs/aggregation_v2_report.md, logs/w13_keyword_switch.log
"""
import csv
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reviewtrace.aggregate import TYPES9, aggregate, connect, input_hash, load_pred, result_hash  # noqa: E402
from reviewtrace.baseline_keywords import KeywordClassifier  # noqa: E402
from reviewtrace.collect import read_jsonl  # noqa: E402
from reviewtrace.provisional import PRED_FIELDS, SEED_WORKER, keyword_rows, seed_human_labels  # noqa: E402

RUN_ID = "kw-a-v1"
PERIODS = [("A", "묶음 A"), ("B", "묶음 B"), (None, "전체")]
SEED_AT = datetime(2026, 12, 6, 13, 43, 20)  # 시험셋 라벨 고정 시각(gold_freeze.json), 재현성을 위해 고정
KW = ROOT / "config" / "keywords_v1.json"
AGG = ROOT / "data" / "agg"


def sha16(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def latest_batch() -> Path:
    runs = sorted(d for d in (ROOT / "data" / "llm").glob("batch_*") if (d / "pred.csv").exists())
    if not runs:
        sys.exit("STOP data/llm/batch_*/pred.csv 가 없다")
    return runs[-1]


def read_csv(p: Path) -> list[dict]:
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def build(con, pred_csv: Path, gold: list[dict]) -> dict:
    load_pred(con, pred_csv, RUN_ID)
    return seed_human_labels(con, gold, at=SEED_AT)


def run_all(con, min_n):
    return {label: aggregate(con, min_n, period=p) for p, label in PERIODS}


def main():
    params = json.loads((ROOT / "data" / "baseline" / "baseline_params.json").read_text(encoding="utf-8"))["A"]
    if sha16(KW) != params["sha256_16"]:
        sys.exit(f"STOP 키워드 사전 해시가 8단계 고정값과 다르다 ({sha16(KW)} != {params['sha256_16']})")
    kc = KeywordClassifier(KW, min_hits=params["min_hits"])
    cfg = json.loads((ROOT / "config" / "aggregation_v2.json").read_text(encoding="utf-8"))
    min_n = cfg["min_sample"]

    bdir = latest_batch()
    llm_rows = read_csv(bdir / "pred.csv")
    m = json.loads((ROOT / "data" / "manifest" / "data_manifest.json").read_text(encoding="utf-8"))
    appid = next(g for g in m["games"] if g["role"] == "main")["appid"]
    src = ROOT / "data" / "clean" / f"{appid}_negative_clean.jsonl"
    if not src.exists():
        sys.exit(f"STOP {src} 가 없다 (원문은 PC 에만 있다)")
    text = {str(r["recommendationid"]): r["review"] for r in read_jsonl(src)}
    rows, missing = keyword_rows(llm_rows, text, kc)
    if missing:
        sys.exit(f"STOP 원문을 못 찾은 리뷰 {len(missing)}건 (예: {missing[:3]})")

    AGG.mkdir(parents=True, exist_ok=True)
    pred_csv = AGG / "pred_kw_v1.csv"
    with pred_csv.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=PRED_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    gold = read_csv(ROOT / "labels" / "eval_v1_labels.csv")
    # 14단계와 같은 방식(줄바꿈 CRLF→LF 통일 뒤 해시)으로 고정본과 비교한다
    gsha = hashlib.sha256((ROOT / "labels" / "eval_v1_labels.csv").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    freeze = json.loads((ROOT / "data" / "eval" / "gold_freeze.json").read_text(encoding="utf-8"))
    if gsha != freeze["sha256"]:
        sys.exit("STOP 시험셋 라벨이 14단계 고정본과 다르다")

    db = AGG / "reviewtrace_v2.duckdb"
    con = connect(db)
    seed = build(con, pred_csv, gold)
    events = con.execute("SELECT count(*) FROM review_events").fetchone()[0]
    seed_events = con.execute("SELECT count(*) FROM review_events WHERE worker = ?", [SEED_WORKER]).fetchone()[0]
    res = run_all(con, min_n)

    # R02: 같은 입력(키워드 예측 + 시험셋 라벨)을 새 메모리 연결 두 개에 넣어 결과 해시를 비교한다.
    # 화면에서 쌓인 사람 검토 이력이 있으면 결과가 달라지는 게 정상이므로 그때는 건너뛴다.
    checks = []
    if events == seed_events:
        for _ in range(2):
            c = connect()
            build(c, pred_csv, gold)
            checks.append((input_hash(c), result_hash(run_all(c, min_n))))
    same = (checks[0] == checks[1] and checks[0][1] == result_hash(res)) if checks else None

    llm_cnt = Counter(t for r in llm_rows if r["status"] != "failed" for t in r["labels"].split(";") if t)
    kw_cnt = Counter(t for r in rows for t in r["labels"].split(";") if t)
    out = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "run_id": RUN_ID,
           "label_source": {"name": "기준선 A (키워드)", "dictionary": KW.name, "sha256_16": params["sha256_16"],
                            "min_hits": params["min_hits"]},
           "review_set_from": bdir.name, "pred_rows": len(rows), "pred_csv_sha256_16": sha16(pred_csv),
           "empty_labels": sum(1 for r in rows if not r["labels"]),
           "seed": {"worker": SEED_WORKER, "source": "labels/eval_v1_labels.csv", "gold_sha256_12": gsha[:12], **seed},
           "review_events": events, "min_n": min_n, "input_hash": input_hash(con), "result_hash": result_hash(res),
           "r02_same_result": same,
           "label_counts_all_reviews": {"keyword": dict(sorted(kw_cnt.items())), "llm_reference": dict(sorted(llm_cnt.items()))},
           "results": res}
    (AGG / "agg_v2.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    write_report(out)
    log = (f"run={RUN_ID} rows={len(rows)} empty={out['empty_labels']} events={events} seed={seed} r02={same} "
           + " ".join(f"{k}:{v['badge']['label']}" for k, v in res.items()))
    print(log)
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "w13_keyword_switch.log").write_text(log + "\n", encoding="utf-8", newline="\n")
    print("완료: data/agg/pred_kw_v1.csv, data/agg/agg_v2.json, docs/aggregation_v2_report.md")


def top(rk):
    return ", ".join(f"{t} {n}" for t, n in rk["ranked"][:3]) or "없음(30건 이상 유형 없음)"


def write_report(out):
    names = {t["id"]: t["name"] for t in json.loads((ROOT / "config" / "types.json").read_text(encoding="utf-8"))["types"]}
    res, seed = out["results"], out["seed"]
    r02 = {True: "같음", False: "**다름**", None: "확인 안 함(화면 검토 이력 있음)"}[out["r02_same_result"]]
    L = ["# 키워드 기준선 + 사람 검토 집계 (13주차-1)", "",
         "14단계 결정(`docs/eval_decision_v1.md`)에 따라 화면 집계의 라벨 출처를 LLM 에서 기준선 A(키워드)로 바꿨다.", "",
         f"- 라벨: 기준선 A `{out['label_source']['dictionary']}` (해시 {out['label_source']['sha256_16']}, min_hits {out['label_source']['min_hits']}, 8단계 고정값)",
         f"- 리뷰 집합: 10단계 배치({out['review_set_from']})와 같은 {out['pred_rows']:,}건. 키워드가 하나도 안 걸린 리뷰 {out['empty_labels']:,}건은 빈 라벨로 남는다.",
         "- 상태: 키워드 라벨은 모두 **사람 검토 전 잠정**(검토대기). 자동확정은 없다.",
         "- 확정 기준 = 사람확정 + 사람수정. 전체 포함 = 확정 기준 + 검토대기(키워드 라벨) + 보류.",
         f"- 사람 검토 이력: 시험셋 직접 라벨 200건(v0.2 고정본, 해시 {seed['gold_sha256_12']})을 넣었다 → "
         + ("이미 들어 있어 건너뜀" if seed.get("skipped") else
            f"키워드와 같아 사람확정 {seed['human_confirmed']}건, 달라서 사람수정 {seed['human_corrected']}건"),
         f"- 전체 이력 {out['review_events']}건. 최소 표본 {out['min_n']}건(`config/aggregation_v2.json`).",
         f"- R02 재현성: {r02} (결과 해시 {out['result_hash'][:12]})",
         "", "## 1. 기간별 배지", "",
         "| 기간 | 리뷰 | 사람 검토 | 배지 | 사유 | 확정 기준 상위 3 | 잠정(전체 포함) 상위 3 |", "|---|---|---|---|---|---|---|"]
    for k, r in res.items():
        human = sum(r["status"].get(s, 0) for s in ("human_confirmed", "human_corrected"))
        L.append(f"| {k} | {r['total']:,} | {human} | **{r['badge']['label']}** | {', '.join(r['badge']['reasons']) or '—'} | "
                 f"{top(r['confirmed'])} | {top(r['all_inclusive'])} |")
    for k, r in res.items():
        c, a = r["confirmed"], r["all_inclusive"]
        L += ["", f"## 2. 유형별 건수 — {k}", "",
              f"| 유형 | 확정 기준 (사람 검토 {c['denominator']}건) | 잠정 (분모 {a['denominator']:,}) | 확정 기준 상태 |", "|---|---|---|---|"]
        for t in [f"T{i:02d}" for i in range(1, 11)]:
            cc, aa = c["counts"].get(t, 0), a["counts"].get(t, 0)
            state = ("기타(순위 제외)" if t == "T10" else "순위 대상" if cc >= out["min_n"]
                     else f"표본 부족 n={cc}" if cc else "—")
            L.append(f"| {t} {names[t]} | {cc} ({c['rates'].get(t, 0):.1%}) | {aa:,} ({a['rates'].get(t, 0):.1%}) | {state} |")
    kw, llm = out["label_counts_all_reviews"]["keyword"], out["label_counts_all_reviews"]["llm_reference"]
    L += ["", "## 3. 라벨 출처별 전체 건수 (참고)", "",
          "같은 리뷰 집합에 키워드와 LLM 이 각각 붙인 라벨 수다. LLM 은 화면 집계에 쓰지 않고 근거 확인용 참고값으로만 남긴다.", "",
          "| 유형 | 키워드(화면 잠정) | LLM(참고, 분류실패 제외) |", "|---|---|---|"]
    for t in [f"T{i:02d}" for i in range(1, 11)]:
        L.append(f"| {t} {names[t]} | {kw.get(t, 0):,} | {llm.get(t, 0):,} |")
    allr = res["전체"]
    human = allr["confirmed"]["counts"]

    def top3(cnt):
        return [t for t, _ in sorted(((t, cnt.get(t, 0)) for t in TYPES9), key=lambda x: (-x[1], x[0]))[:3]]
    h3, k3, l3 = top3(human), top3(kw), top3(llm)
    same = "같다" if sorted(h3) == sorted(k3) else "다르다"
    L += ["", "## 4. 해석", "",
          f"- 전체 기간 상위 3 구성(표본 수 조건 없이 건수 순): 사람 검토 {'·'.join(h3)} / 키워드 잠정 {'·'.join(k3)} / LLM 참고 {'·'.join(l3)}. "
          f"키워드 잠정의 상위 3 구성은 사람 검토와 {same}. 다만 지금 사람 검토 200건은 시험셋 정답이라, 14-1단계와 같은 이유로 이 일치를 키워드가 맞다는 근거로 쓰지 않는다. "
          "또 사람 검토는 T03 외에 30건을 넘는 유형이 없어 순위로 확정할 수 없다.",
          f"- 키워드가 하나도 안 걸린 리뷰가 {out['empty_labels']:,}건({out['empty_labels'] / out['pred_rows']:.0%})이다. 이 리뷰는 잠정 집계에서 빈 라벨로 분모에만 들어가므로 검토 큐에서 먼저 볼 대상이다.",
          "- 키워드는 사운드(T09)·UI(T06)를 사람보다 훨씬 많이 고른다(전체 잠정 T09 14.6% vs 사람 검토 1.5%). 낱말이 언급만 돼도 걸리기 때문이며, 잠정 비율을 그대로 결론으로 쓰면 안 되는 이유다.",
          "- 12단계 배지는 LLM 자동확정 라벨로 '순위 확정'이었지만, 14단계에서 그 상위 3이 사람 라벨과 달랐다. "
          "그래서 이제 순위는 사람이 검토한 리뷰로만 정하고, 키워드 잠정 집계는 '사람 검토 전'으로만 보여 준다.",
          "- 사람 검토가 시험셋 200건뿐이라 기간별(묶음 A·B)로는 30건을 넘는 유형이 거의 없다. 화면은 이 경우 '표본 부족'을 그대로 보여 준다.",
          "- 키워드 기준선도 시험셋 macro-F1 0.380으로 정확하지 않다(14단계). 잠정 집계는 검토 우선순위를 정하는 데만 쓰고 결론은 확정 기준으로 낸다.",
          "- 검토 큐는 사용자가 고른 기간의 검토대기만 보여 준다(A7).", ""]
    (ROOT / "docs" / "aggregation_v2_report.md").write_text("\n".join(L), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
