"""13주차: 화면 집계를 키워드 기준선(A)으로 바꾼다 (14단계 운영 결정 '기준선 + 사람 검토').

- 모든 리뷰의 화면 라벨은 기준선 A(config/keywords_v1.json, min_hits 고정값)가 붙인다.
- 키워드 라벨은 모두 '사람 검토 전 잠정'이므로 상태는 전부 pending_review 로 둔다.
  자동확정(auto_confirmed)은 더 이상 만들지 않는다. 14단계에서 자동확정이 오류를 걸러 내지 못했기 때문이다.
- 그래서 확정 기준 집계에는 사람이 확인·수정한 리뷰(human_confirmed·human_corrected)만 들어간다.
- LLM 라벨은 참고값으로만 옆 칸(llm_labels·llm_status)에 남긴다. 집계에는 쓰지 않는다.
- 이 파일이 만드는 CSV 에는 원문이 없다(리뷰 ID·날짜·라벨·건수만).
"""
from __future__ import annotations

from reviewtrace.aggregate import record_review

PRED_FIELDS = ["review_id", "period", "day", "language", "labels", "other_note", "status", "confidence",
               "sarcasm_suspected", "evidence_ok", "schema_ok", "error_code",
               "kw_hits", "llm_labels", "llm_status", "llm_confidence"]
SEED_WORKER = "장민수(시험셋 직접 라벨 v0.2)"


def keyword_rows(llm_rows: list[dict], text: dict[str, str], kc) -> tuple[list[dict], list[str]]:
    """10단계 배치와 같은 리뷰 집합·기간 정보에 키워드 라벨을 붙인다. 원문을 못 찾은 ID 는 따로 돌려준다."""
    out, missing = [], []
    for r in llm_rows:
        rid = r["review_id"]
        if rid not in text:
            missing.append(rid)
            continue
        hits = {t: n for t, n in kc.hits(text[rid]).items() if n >= kc.min_hits}
        out.append({
            "review_id": rid, "period": r["period"], "day": r["day"], "language": r["language"],
            "labels": ";".join(sorted(hits)), "other_note": "", "status": "pending_review", "confidence": "",
            "sarcasm_suspected": 0, "evidence_ok": 0, "schema_ok": 1, "error_code": "",
            "kw_hits": ";".join(f"{t}:{n}" for t, n in sorted(hits.items())),
            "llm_labels": r.get("labels", ""), "llm_status": r.get("status", ""),
            "llm_confidence": r.get("confidence", ""),
        })
    return out, missing


def seed_human_labels(con, gold: list[dict], worker: str = SEED_WORKER, at=None) -> dict:
    """직접 붙인 라벨(시험셋 고정본)을 사람 검토 이력으로 넣는다.

    키워드 라벨과 같으면 사람확정, 다르면 사람수정(직접 라벨로 바꿈). 이미 이 작업자 이력이 있으면 건너뛴다.
    """
    done = con.execute("SELECT count(*) FROM review_events WHERE worker = ?", [worker]).fetchone()[0]
    if done:
        return {"skipped": True, "existing": done}
    out = {"skipped": False, "human_confirmed": 0, "human_corrected": 0, "not_found": 0}
    for g in gold:
        cur = con.execute("SELECT labels FROM current WHERE review_id = ?", [g["review_id"]]).fetchone()
        if cur is None:
            out["not_found"] += 1
            continue
        labels = sorted(set(g["labels"].split(";")) - {""})
        if ";".join(labels) == cur[0]:
            record_review(con, g["review_id"], "human_confirmed", worker, note="시험셋 직접 라벨과 키워드 라벨 일치", at=at)
            out["human_confirmed"] += 1
        else:
            record_review(con, g["review_id"], "human_corrected", worker, labels=labels,
                          other_note=g.get("other_note", ""), note="시험셋 직접 라벨로 수정", at=at)
            out["human_corrected"] += 1
    return out
