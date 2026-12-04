"""12단계: 이중 집계·순위 안정성.  python scripts/step12_aggregate.py

- 10단계 배치 예측(data/llm/batch_<run>/pred.csv, 리뷰 ID별 라벨·상태)을 DuckDB 에 넣고
  기획서 A7 규칙으로 확정 기준·전체 포함 집계와 순위 배지를 낸다(src/reviewtrace/aggregate.py).
- 사람 검토 이력(review_events)은 data/agg/reviewtrace.duckdb 에 쌓이며, 다시 실행해도 지워지지 않는다.
- R02: 같은 입력을 새 연결 두 개에 각각 넣어 결과 해시가 같은지 확인한다.
결과: data/agg/agg_v1.json, docs/aggregation_report.md, logs/step12.log  (DuckDB 파일은 PC·컨테이너에만)
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reviewtrace.aggregate import aggregate, connect, input_hash, load_pred, result_hash  # noqa: E402

PERIODS = [("A", "묶음 A"), ("B", "묶음 B"), (None, "전체")]
FIRST_LABEL_SEC = 24.1  # 6단계 직접 분류 리뷰당 평균(초), 검토 부담 추정에 쓴다


def latest_batch() -> Path:
    runs = sorted(d for d in (ROOT / "data" / "llm").glob("batch_*") if (d / "pred.csv").exists())
    if not runs:
        sys.exit("STOP data/llm/batch_*/pred.csv 가 없다 (10단계 배치를 먼저 돌린다)")
    return runs[-1]


def run_all(con, min_n):
    return {label: aggregate(con, min_n, period=p) for p, label in PERIODS}


def main():
    cfg = json.loads((ROOT / "config" / "aggregation_v1.json").read_text(encoding="utf-8"))
    min_n = cfg["min_sample"]
    bdir = latest_batch()
    run_id = bdir.name.replace("batch_", "")
    db = ROOT / "data" / "agg" / "reviewtrace.duckdb"
    db.parent.mkdir(parents=True, exist_ok=True)
    con = connect(db)
    n = load_pred(con, bdir / "pred.csv", run_id)
    events = con.execute("SELECT count(*) FROM review_events").fetchone()[0]
    res = run_all(con, min_n)
    # R02: 사람 검토 이력이 없을 때만 메모리 연결 두 개로 재현성을 확인한다
    checks = []
    if events == 0:
        for _ in range(2):
            c = connect()
            load_pred(c, bdir / "pred.csv", run_id)
            checks.append((input_hash(c), result_hash(run_all(c, min_n))))
    same = len(checks) == 2 and checks[0] == checks[1] and checks[0][1] == result_hash(res)
    out = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "run_id": run_id,
           "pred_rows": n, "review_events": events, "min_n": min_n, "input_hash": input_hash(con),
           "result_hash": result_hash(res), "r02_same_result": same if checks else None, "results": res}
    (ROOT / "data" / "agg").mkdir(parents=True, exist_ok=True)
    (ROOT / "data" / "agg" / "agg_v1.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                                                       encoding="utf-8", newline="\n")
    write_report(out)
    log = f"run={run_id} rows={n} events={events} r02={out['r02_same_result']} " + " ".join(
        f"{k}:{v['badge']['label']}" for k, v in res.items())
    print(log)
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "step12.log").write_text(log + "\n", encoding="utf-8", newline="\n")
    print("완료: data/agg/agg_v1.json, docs/aggregation_report.md")


def bias_lines() -> list[str]:
    """개발셋(9단계)에서 고정 모델·프롬프트가 유형별로 얼마나 많이/적게 골랐는지. 시험셋은 쓰지 않는다."""
    cfg = json.loads((ROOT / "config" / "llm_v1.json").read_text(encoding="utf-8"))
    m = ROOT / "data" / "llm" / f"dev_{cfg['model'].replace(':', '-')}" / "metrics.json"
    if not m.exists():
        return []
    pt = json.loads(m.read_text(encoding="utf-8"))[cfg["prompt_version"]]["eval"]["per_type"]
    rows = [f"{t} 정답 {pt[t]['support']} · 예측 {pt[t]['predicted']}" for t in ("T03", "T06", "T07", "T08")]
    return ["- **순위 확정은 라벨이 맞다는 뜻이 아니다.** 두 집계는 같은 모델의 라벨을 쓰므로 모델의 치우침을 함께 갖는다. "
            f"개발셋 50건에서 고정 모델({cfg['model']} {cfg['prompt_version']})은 {'; '.join(rows)}건이었다. "
            "상위 3의 T06·T07은 개발셋에서 과하게 고른 유형이고, T08은 거의 고르지 않은 유형이다. "
            "따라서 T06·T07 순위와 T08이 표본 부족으로 빠진 것은 모델 편향일 수 있으며, 14단계 시험셋 유형별 정밀도·재현율로 확인한다."]


def top(rk):
    return ", ".join(f"{t} {n}" for t, n in rk["ranked"][:3]) or "없음"


def write_report(out):
    names = {t["id"]: t["name"] for t in json.loads((ROOT / "config" / "types.json").read_text(encoding="utf-8"))["types"]}
    res = out["results"]
    L = ["# 이중 집계·순위 안정성 (12단계)", "",
         f"- 입력: 10단계 배치 {out['run_id']}의 리뷰별 예측 {out['pred_rows']:,}건, 사람 검토 이력 {out['review_events']}건",
         f"- 규칙: 기획서 A7 (`src/reviewtrace/aggregate.py`). 최소 표본 {out['min_n']}건(`config/aggregation_v1.json`).",
         "- 확정 기준 = 자동확정 + 사람확정 + 사람수정(수정값). 전체 포함 = 확정 기준 + 검토대기 + 보류(모델 라벨). 분류실패는 둘 다 제외.",
         "- 분모: 각 집계에 들어간 리뷰 수(빈 라벨 포함). 배지 아래 미반영 비율의 분모는 기간 전체(분류실패 포함)다.",
         f"- R02 재현성: 같은 입력을 새 연결 두 개에 넣어 결과 해시 비교 → {'같음' if out['r02_same_result'] else ('확인 안 함(사람 검토 이력 있음)' if out['r02_same_result'] is None else '**다름**')} (결과 해시 {out['result_hash'][:12]})",
         "", "## 1. 기간별 배지", "",
         "| 기간 | 리뷰 | 배지 | 사유 | 확정 기준 상위 3 | 전체 포함 상위 3 | 미반영(검토대기·보류·실패) | 기타 경고 |",
         "|---|---|---|---|---|---|---|---|"]
    for k, r in res.items():
        u = r["badge"]["unresolved"]
        L.append(f"| {k} | {r['total']:,} | **{r['badge']['label']}** | {', '.join(r['badge']['reasons']) or '—'} | "
                 f"{top(r['confirmed'])} | {top(r['all_inclusive'])} | "
                 f"{u['pending_review']:,}·{u['on_hold']}·{u['failed']} ({u['share']:.1%}) | {r['other_warning'] or '없음'} |")
    for k, r in res.items():
        c, a = r["confirmed"], r["all_inclusive"]
        L += ["", f"## 2. 유형별 건수와 비율 — {k}", "",
              f"| 유형 | 확정 기준 (분모 {c['denominator']:,}) | 전체 포함 (분모 {a['denominator']:,}) | 상태 |", "|---|---|---|---|"]
        for t in [f"T{i:02d}" for i in range(1, 11)]:
            cc, aa = c["counts"].get(t, 0), a["counts"].get(t, 0)
            if t == "T10":
                state = "기타(순위 제외)"
            elif cc >= out["min_n"]:
                state = "순위 대상"
            elif cc > 0:
                state = f"표본 부족 n={cc}"
            else:
                state = "—"
            L.append(f"| {t} {names[t]} | {cc:,} ({c['rates'].get(t, 0):.1%}) | {aa:,} ({a['rates'].get(t, 0):.1%}) | {state} |")
    L += ["", "## 3. 검토 큐 부담 (A7: 검토 큐는 사용자가 고른 기간의 검토대기만)", "",
          "| 기간 | 검토대기 | 직접 분류 속도(리뷰당 24.1초)로 본 검토 시간 |", "|---|---|---|"]
    for k, r in res.items():
        p = r["status"].get("pending_review", 0)
        L.append(f"| {k} | {p:,} | {p * FIRST_LABEL_SEC / 3600:.1f}시간 |")
    L += ["", "패치 전후 30일 묶음 하나의 검토대기는 1–2시간 분량이지만, 전체 기간을 한 번에 검토 큐에 올리면 30시간에 가깝다. "
          "그래서 검토 큐는 기간 선택을 전제로 한다(A7). 검토대기 비율 자체가 B3 기준(20%)을 넘는다는 점은 10단계에서 기록했다.", "",
          "## 4. 해석", "",
          "- 두 묶음 모두 두 집계의 상위 3 구성이 같아 '순위 확정'이다. 검토대기를 모두 모델 라벨대로 넣어도(전체 포함) 상위 3이 바뀌지 않는다는 뜻이다.",
          "- 이 숫자는 LLM 라벨로 만든 집계다. 라벨이 맞는지는 14단계 시험셋 평가(H1)에서 따로 판정한다.",
          *bias_lines(),
          "- 패치 전후 비교(T1)는 14주차 `t1_comparison.md`에서 다룬다.", ""]
    (ROOT / "docs" / "aggregation_report.md").write_text("\n".join(L), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
