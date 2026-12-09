"""13주차: 키워드 잠정 분류 배치와 상태 파일 (AT-04 장애 복구, AT-07 진행 중 화면).

- 리뷰마다 키워드 라벨(잠정)을 붙이고, 원하면 LLM 참고 라벨도 붙인다(외부 호출 단계).
- 한 건씩 체크포인트(runs/<run>/kw_trace.jsonl, PC 에만)에 덧붙이므로 멈춰도 리뷰 ID 기준으로 이어 간다.
- 진행 상황은 상태 파일(data/agg/batch_state_<game>.json)에 쓴다. 화면은 이 파일을 읽어
  '대기(배치 진행)'이면 진행률을, '장애'이면 실패 시각과 오류 코드를 직전 성공 결과 위에 띄운다.
- 집계 DB 는 배치가 끝까지 성공했을 때만 바꾼다. 그래서 장애가 나도 화면 숫자는 직전 성공 결과 그대로다.
- 공급자 오류(429·5xx·시간 초과·연결 실패)는 배치를 멈추고 '장애'로 남긴다. 장애 주입(fail_at)은
  AT-04 를 확인하려고 정해진 번째 외부 호출에서 같은 오류를 일부러 일으키는 시험용 옵션이다.
"""
from __future__ import annotations

import csv
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from reviewtrace.aggregate import connect, load_pred
from reviewtrace.batch import append_trace, read_trace
from reviewtrace.ollama_client import ProviderError
from reviewtrace.provisional import PRED_FIELDS


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_state(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None


def write_state(path: Path, state: dict) -> None:
    """화면이 반쯤 쓴 파일을 읽지 않도록 임시 파일에 쓰고 바꿔 끼운다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class FaultInjector:
    """n 번째 외부 호출에서 공급자 오류를 일으킨다(AT-04 시험용). 한 번 실행에 한 번만 일으킨다."""

    def __init__(self, fail_at: int | None, code: str = "provider_http_429"):
        self.fail_at, self.code, self.calls = fail_at, code, 0

    def __call__(self) -> None:
        self.calls += 1
        if self.fail_at is not None and self.calls == self.fail_at:
            raise ProviderError(self.code, "장애 주입 시험")


def _row(it: dict, kc, llm: dict | None) -> dict:
    hits = {t: n for t, n in kc.hits(it["review"]).items() if n >= kc.min_hits}
    return {"review_id": it["review_id"], "period": it["period"], "day": it["day"], "language": it["language"],
            "labels": ";".join(sorted(hits)), "kw_hits": ";".join(f"{t}:{n}" for t, n in sorted(hits.items())),
            "llm_labels": ";".join(llm["labels"]) if llm else "", "llm_status": llm["status"] if llm else "",
            "llm_confidence": llm["confidence"] if llm else "",
            "llm_evidence": llm.get("evidence_span", "") if llm else "",
            "llm_evidence_ok": int(bool(llm.get("evidence_ok"))) if llm else "",
            "at": now_iso()}


def pred_rows(items: list[dict], done: dict) -> list[dict]:
    """체크포인트를 집계 입력 형식으로. 상태는 모두 검토대기(사람 검토 전 잠정)."""
    out = []
    for it in items:
        r = done[it["review_id"]]
        out.append({"review_id": r["review_id"], "period": r["period"], "day": r["day"], "language": r["language"],
                    "labels": r["labels"], "other_note": "", "status": "pending_review", "confidence": "",
                    "sarcasm_suspected": 0, "evidence_ok": 0, "schema_ok": 1, "error_code": "",
                    "kw_hits": r["kw_hits"], "llm_labels": r["llm_labels"], "llm_status": r["llm_status"],
                    "llm_confidence": r["llm_confidence"]})
    return out


def _commit_db(db_path: Path, pred_csv: Path, run_id: str, tries: int = 5, sleep=time.sleep) -> int:
    """화면 서버가 잠깐 DB 를 열고 있으면 조금 기다렸다 다시 쓴다."""
    last = None
    for k in range(tries):
        try:
            con = connect(db_path)
            try:
                return load_pred(con, pred_csv, run_id)
            finally:
                con.close()
        except Exception as e:  # duckdb.IOException (파일 잠금)
            last = e
            sleep(1 + k)
    raise last


def run(items: list[dict], kc, *, game: str, run_id: str, run_dir: Path, state_path: Path, db_path: Path,
        llm=None, fault: FaultInjector | None = None, delay: float = 0.0, sleep=time.sleep) -> dict:
    """배치를 한 번 돈다. 끝나면 상태(success/failed)를 돌려준다. 다시 부르면 남은 리뷰만 처리한다."""
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt = run_dir / "kw_trace.jsonl"
    done = read_trace(ckpt)
    prev = read_state(state_path) or {}
    state = {"game": game, "run_id": run_id, "status": "running", "total": len(items), "done": len(done),
             "started_at": now_iso(), "updated_at": now_iso(), "failed_at": None, "error_code": None,
             "resumed_from": len(done) if done else 0, "llm_reference": llm is not None,
             "last_success": prev.get("last_success")}
    write_state(state_path, state)
    todo = [it for it in items if it["review_id"] not in done]
    try:
        with ckpt.open("a", encoding="utf-8", newline="\n") as f:
            for i, it in enumerate(todo, 1):
                if fault:
                    fault()
                rec = None
                if llm is not None:
                    rec = llm(it)
                    code = rec.get("error_code") or ""
                    if code.startswith("provider_"):
                        raise ProviderError(code, "LLM 참고 라벨 호출 실패")
                row = _row(it, kc, rec)
                append_trace(f, row)
                done[it["review_id"]] = row
                if delay:
                    sleep(delay)
                if delay or i % 25 == 0 or i == len(todo):
                    state.update(done=len(done), updated_at=now_iso())
                    write_state(state_path, state)
    except ProviderError as e:
        state.update(status="failed", done=len(done), failed_at=now_iso(), updated_at=now_iso(), error_code=e.code)
        write_state(state_path, state)
        return state
    missing = [it["review_id"] for it in items if it["review_id"] not in done]
    pred_csv = run_dir / "pred.csv"
    with pred_csv.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=PRED_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(pred_rows(items, done))
    n = _commit_db(db_path, pred_csv, run_id, sleep=sleep)
    fin = now_iso()
    state.update(status="success", done=len(done), updated_at=fin, failed_at=None, error_code=None,
                 last_success={"run_id": run_id, "finished_at": fin, "rows": n, "missing": len(missing)})
    write_state(state_path, state)
    return state
