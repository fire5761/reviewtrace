"""12단계: DuckDB 이중 집계와 순위 안정성 (기획서 A7, R02·R04·R05).

상태별 반영 (A4 표)
  확정 기준 = auto_confirmed + human_confirmed + human_corrected(수정값)
  전체 포함 = 확정 기준 + pending_review + on_hold(모델 라벨)
  failed 는 두 집계 모두에서 뺀다.
분모 (A7 '분석 대상 비추천 리뷰 수, labels=[] 포함')
  각 집계에 들어간 리뷰 수를 그 집계의 분모로 쓴다(빈 라벨 포함). 배지 아래에는
  기간 전체(분류실패 포함) 대비 검토대기·보류·분류실패 건수와 비율을 따로 적는다.
순위 안정성
  각 집계에서 n ≥ 최소 표본(30, config/aggregation_v1.json)인 T01–T09 만 순위에 올린다.
  두 집계의 상위 3 '구성'이 같고, 어느 집계에도 3·4위 동률이 없으면 '순위 확정', 아니면 '순위 미확정'.
  기타(T10)가 확정 기준 3위 건수 이상이면 '게임 외 사유 n건' 경고.
사람 검토(R05)
  review_events 에 작업자·시각·이전 값과 함께 쌓고, 리뷰마다 마지막 이벤트가 현재 상태가 된다.
같은 입력·버전이면 같은 숫자(R02): 결과에 입력 해시와 결과 해시를 남긴다.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import duckdb

TYPES9 = [f"T{i:02d}" for i in range(1, 10)]
CONFIRMED = ("auto_confirmed", "human_confirmed", "human_corrected")
ALL_INCLUSIVE = CONFIRMED + ("pending_review", "on_hold")
HUMAN_ACTIONS = ("human_confirmed", "human_corrected", "on_hold")

SCHEMA = """
CREATE TABLE IF NOT EXISTS pred (
  review_id VARCHAR PRIMARY KEY, period VARCHAR, day DATE, language VARCHAR,
  labels VARCHAR, other_note VARCHAR, status VARCHAR, confidence DOUBLE,
  sarcasm_suspected BOOLEAN, evidence_ok BOOLEAN, schema_ok BOOLEAN, error_code VARCHAR, run_id VARCHAR);
CREATE TABLE IF NOT EXISTS review_events (
  event_id INTEGER, review_id VARCHAR, action VARCHAR, labels VARCHAR, other_note VARCHAR,
  worker VARCHAR, at_ts TIMESTAMP, prev_status VARCHAR, prev_labels VARCHAR, note VARCHAR);
CREATE OR REPLACE VIEW current AS
WITH last AS (
  SELECT * FROM review_events QUALIFY row_number() OVER (PARTITION BY review_id ORDER BY event_id DESC) = 1)
SELECT p.review_id, p.period, p.day, p.language, p.run_id,
       COALESCE(l.action, p.status) AS status,
       CASE WHEN l.action = 'human_corrected' THEN l.labels ELSE p.labels END AS labels,
       CASE WHEN l.action = 'human_corrected' THEN l.other_note ELSE p.other_note END AS other_note,
       p.labels AS model_labels, p.status AS model_status
FROM pred p LEFT JOIN last l USING (review_id);
"""


def connect(path: str | Path = ":memory:") -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(str(path))
    con.execute(SCHEMA)
    return con


def load_pred(con, pred_csv: Path, run_id: str) -> int:
    """배치 예측(리뷰 ID별 라벨·상태)을 넣는다. 같은 run 을 다시 넣으면 덮어쓴다."""
    con.execute("DELETE FROM pred WHERE run_id = ?", [run_id])
    con.execute(f"""
        INSERT INTO pred SELECT CAST(review_id AS VARCHAR), period, CAST(day AS DATE), language,
          COALESCE(labels, ''), COALESCE(other_note, ''), status, confidence,
          sarcasm_suspected = 1, evidence_ok = 1, schema_ok = 1, COALESCE(error_code, ''), '{run_id}'
        FROM read_csv('{pred_csv.as_posix()}', header=true, all_varchar=false,
                      types={{'review_id': 'VARCHAR', 'labels': 'VARCHAR', 'other_note': 'VARCHAR', 'error_code': 'VARCHAR'}})
    """)
    return con.execute("SELECT count(*) FROM pred WHERE run_id = ?", [run_id]).fetchone()[0]


def record_review(con, review_id: str, action: str, worker: str, labels: list[str] | None = None,
                  other_note: str = "", note: str = "", at: datetime | None = None) -> dict:
    """사람 검토 결과를 이력으로 남긴다(R05). 수정이 아니면 라벨은 모델 값을 그대로 쓴다."""
    if action not in HUMAN_ACTIONS:
        raise ValueError(f"알 수 없는 검토 동작: {action}")
    cur = con.execute("SELECT status, labels FROM current WHERE review_id = ?", [review_id]).fetchone()
    if cur is None:
        raise KeyError(review_id)
    if action == "human_corrected":
        if labels is None:
            raise ValueError("사람수정은 라벨을 함께 준다")
        bad = [t for t in labels if t not in TYPES9 + ["T10"]]
        if bad:
            raise ValueError(f"알 수 없는 유형 {bad}")
    eid = con.execute("SELECT COALESCE(max(event_id), 0) + 1 FROM review_events").fetchone()[0]
    at = at or datetime.now(timezone.utc).replace(tzinfo=None)
    lab = ";".join(sorted(set(labels))) if labels is not None else None
    con.execute("INSERT INTO review_events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [eid, review_id, action, lab, other_note if lab and "T10" in lab else "", worker, at,
                 cur[0], cur[1], note])
    return {"event_id": eid, "review_id": review_id, "action": action, "prev_status": cur[0], "prev_labels": cur[1]}


def _where(period: str | None, start: str | None, end: str | None) -> tuple[str, list]:
    cond, args = [], []
    if period:
        cond.append("period = ?")
        args.append(period)
    if start:
        cond.append("day >= CAST(? AS DATE)")
        args.append(start)
    if end:
        cond.append("day <= CAST(? AS DATE)")
        args.append(end)
    return (" AND ".join(cond) or "TRUE"), args


def counts(con, statuses: tuple, period=None, start=None, end=None) -> tuple[int, dict]:
    w, a = _where(period, start, end)
    st = ",".join(f"'{s}'" for s in statuses)
    n = con.execute(f"SELECT count(*) FROM current WHERE {w} AND status IN ({st})", a).fetchone()[0]
    rows = con.execute(f"""
        SELECT t, count(DISTINCT review_id) FROM (
          SELECT review_id, unnest(string_split(labels, ';')) AS t FROM current
          WHERE {w} AND status IN ({st}) AND labels <> '')
        GROUP BY t ORDER BY t""", a).fetchall()
    return n, {t: c for t, c in rows}


def ranking(cnt: dict, min_n: int) -> dict:
    ranked = sorted(((t, cnt.get(t, 0)) for t in TYPES9 if cnt.get(t, 0) >= min_n), key=lambda x: (-x[1], x[0]))
    return {"ranked": ranked, "top3": sorted(t for t, _ in ranked[:3]),
            "tie_3_4": len(ranked) >= 4 and ranked[2][1] == ranked[3][1],
            "insufficient": sorted(t for t in TYPES9 if 0 < cnt.get(t, 0) < min_n)}


def aggregate(con, min_n: int = 30, period=None, start=None, end=None) -> dict:
    w, a = _where(period, start, end)
    status = dict(con.execute(f"SELECT status, count(*) FROM current WHERE {w} GROUP BY status", a).fetchall())
    total = sum(status.values())
    out = {"filter": {"period": period, "start": start, "end": end}, "min_n": min_n, "total": total,
           "status": dict(sorted(status.items()))}
    for name, sts in (("confirmed", CONFIRMED), ("all_inclusive", ALL_INCLUSIVE)):
        n, cnt = counts(con, sts, period, start, end)
        out[name] = {"denominator": n, "counts": cnt,
                     "rates": {t: round(c / n, 4) for t, c in cnt.items()} if n else {},
                     **ranking(cnt, min_n)}
    c, ai = out["confirmed"], out["all_inclusive"]
    reasons = []
    if len(c["top3"]) < 3 or len(ai["top3"]) < 3:
        reasons.append("순위 대상 3개 미만")
    if c["top3"] != ai["top3"]:
        reasons.append("구성 다름")
    if c["tie_3_4"] or ai["tie_3_4"]:
        reasons.append("3·4위 동률")
    unresolved = sum(status.get(s, 0) for s in ("pending_review", "on_hold", "failed"))
    third = c["ranked"][2][1] if len(c["ranked"]) >= 3 else None
    t10 = c["counts"].get("T10", 0)
    out["badge"] = {"stable": not reasons, "label": "순위 확정" if not reasons else "순위 미확정",
                    "reasons": reasons,
                    "unresolved": {"pending_review": status.get("pending_review", 0),
                                   "on_hold": status.get("on_hold", 0), "failed": status.get("failed", 0),
                                   "n": unresolved, "share": round(unresolved / total, 4) if total else None}}
    out["other_warning"] = (f"게임 외 사유 {t10}건" if third is not None and t10 >= third else None)
    return out


def input_hash(con) -> str:
    rows = con.execute("SELECT review_id, status, labels FROM current ORDER BY review_id").fetchall()
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()


def result_hash(res: dict) -> str:
    return hashlib.sha256(json.dumps(res, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
