"""13주차 화면용 조회·검토 로직 (화면 ① 불만 현황 · ② 근거 상세 · ③ 검토 큐 · 새 리뷰 넣어 보기).

집계 규칙은 aggregate.py(A7) 그대로 쓰고, 여기서는 화면에 필요한 모양으로만 묶는다.
- 라벨은 키워드 기준선(잠정), 순위는 사람 검토 기준(14단계 결정, config/aggregation_v2.json)
- LLM 라벨과 근거 구절은 참고로만 보여 준다
- 원문은 PC 메모리에서만 읽고 어디에도 쓰지 않는다
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from reviewtrace.aggregate import TYPES9, aggregate, counts, ranking, record_review, _where
from reviewtrace.kwbatch import read_state

TYPES10 = [f"T{i:02d}" for i in range(1, 11)]
HUMAN = ("human_confirmed", "human_corrected")
STATUS_KO = {"pending_review": "검토대기(사람 검토 전 잠정)", "human_confirmed": "사람확정",
             "human_corrected": "사람수정", "on_hold": "보류", "auto_confirmed": "자동확정", "failed": "분류실패"}


@dataclass
class Game:
    key: str
    name: str
    db_path: Path
    state_path: Path
    text: dict = field(default_factory=dict)  # review_id → 원문 (PC 메모리에서만)
    ref: dict = field(default_factory=dict)   # review_id → LLM 참고 라벨·근거, 키워드 적중 수
    periods: dict = field(default_factory=dict)  # "A" → (시작, 끝)
    fallback_success: dict | None = None


def matched_terms(kc, text: str) -> dict[str, list[str]]:
    """키워드 라벨의 근거: 유형별로 실제로 걸린 낱말."""
    low, out = text.lower(), {}
    for t, (pats, kos) in kc.rules.items():
        found = [m.group(0) for p in pats for m in [p.search(low)] if m] + [k for k in kos if k in text]
        if len(found) >= kc.min_hits:
            out[t] = sorted(set(found))
    return out


def batch_view(g: Game) -> dict:
    """상태 파일로 화면 배너를 정한다(A6: 정상·대기·장애)."""
    st = read_state(g.state_path)
    last = (st or {}).get("last_success") or g.fallback_success
    if st is None or st["status"] == "success":
        return {"state": "정상" if last else "결과 없음", "last_success": last}
    pct = round(100 * st["done"] / st["total"], 1) if st["total"] else 0.0
    if st["status"] == "running":
        return {"state": "대기", "progress": pct, "done": st["done"], "total": st["total"],
                "updated_at": st["updated_at"], "last_success": last}
    return {"state": "장애", "failed_at": st["failed_at"], "error_code": st["error_code"], "progress": pct,
            "done": st["done"], "total": st["total"], "last_success": last,
            "next_action": "공급자 상태 확인 후 같은 명령으로 다시 실행하면 리뷰 ID 기준으로 이어서 처리한다"}


def dashboard(con, g: Game, min_n: int, period=None, start=None, end=None) -> dict:
    agg = aggregate(con, min_n, period=period, start=start, end=end)
    _, pend = counts(con, ("pending_review",), period, start, end)
    c, a = agg["confirmed"], agg["all_inclusive"]
    rows = []
    for t in TYPES10:
        cc = c["counts"].get(t, 0)
        rows.append({"type": t, "confirmed": cc, "confirmed_rate": c["rates"].get(t, 0),
                     "provisional": a["counts"].get(t, 0), "provisional_rate": a["rates"].get(t, 0),
                     "pending": pend.get(t, 0),
                     "state": ("기타(순위 제외)" if t == "T10" else "순위 대상" if cc >= min_n
                               else f"표본 부족 n={cc}" if cc else "사람 검토 없음")})
    human = sum(agg["status"].get(s, 0) for s in HUMAN)
    if agg["badge"]["stable"]:
        conclusion = "사람 검토 기준 상위 3: " + ", ".join(t for t, _ in c["ranked"][:3])
    else:
        conclusion = "결론 보류 — " + ", ".join(agg["badge"]["reasons"])
    return {"game": g.key, "game_name": g.name, "filter": agg["filter"], "min_n": min_n, "total": agg["total"],
            "status": agg["status"], "human_reviewed": human, "badge": agg["badge"], "conclusion": conclusion,
            "confirmed_ranked": c["ranked"], "provisional_ranked": a["ranked"][:3],
            "confirmed_denominator": c["denominator"], "provisional_denominator": a["denominator"],
            "other_warning": agg["other_warning"], "types": rows, "batch": batch_view(g),
            "basis": "라벨: 키워드 기준선(사람 검토 전 잠정) · 순위: 사람이 확정·수정한 리뷰만"}


_TERMS: dict = {}  # (게임, 리뷰 ID) → 유형별 걸린 낱말. 원문은 바뀌지 않으므로 서버가 켜져 있는 동안 재사용한다


def _terms(g: Game, kc, rid: str) -> dict[str, list[str]]:
    k = (g.key, rid)
    if k not in _TERMS:
        txt = g.text.get(rid)
        _TERMS[k] = matched_terms(kc, txt) if txt else {}
    return _TERMS[k]


def overview(con, g: Game, kc, min_n: int, period=None, start=None, end=None, summary: dict | None = None,
             scope_key: str | None = None, top_terms: int = 5) -> dict:
    """첫 화면(15주차): 고른 기간의 모든 리뷰에 대한 자동 분석(키워드) 결과와 사람 검증 표본 비교. 읽기 전용.

    - 자동 분석: 사람 검토 여부와 관계없이 키워드 라벨(model_labels)을 리뷰 전부에서 센다.
    - 유형별로 많이 나오는 내용: 그 유형으로 분류된 리뷰에서 실제로 걸린 낱말 상위, LLM 인용 요약(있으면).
    - 사람 검증: 사람이 확정·수정한 리뷰의 유형별 건수. 자동 분석 상위 3과 구성·순서가 같은지, 30건 미만 유형이 있는지.
    - 공식 순위 규칙(aggregate)과 DB 는 바꾸지 않는다.
    """
    w, a = _where(period, start, end)
    rows = con.execute(f"SELECT review_id, model_labels, period FROM current WHERE {w}", a).fetchall()
    n = len(rows)
    cnt: Counter = Counter()
    terms: dict[str, Counter] = {}
    for rid, ml, _ in rows:
        labs = [t for t in (ml or "").split(";") if t]
        cnt.update(labs)
        if labs and rid in g.text:
            mt = _terms(g, kc, rid)
            for t in labs:
                terms.setdefault(t, Counter()).update(mt.get(t, []))
    auto = sorted(((t, c) for t, c in cnt.items() if t in TYPES9), key=lambda x: (-x[1], x[0]))
    auto_top3 = [t for t, _ in auto[:3]]
    hn, hc = counts(con, HUMAN, period, start, end)
    h_order = sorted(((t, hc.get(t, 0)) for t in TYPES9 if hc.get(t, 0) > 0), key=lambda x: (-x[1], x[0]))
    h_top3 = [t for t, _ in h_order[:3]]
    hper = dict(con.execute(f"SELECT coalesce(period, '-'), count(*) FROM current WHERE {w} AND status IN ('human_confirmed', 'human_corrected') GROUP BY 1", a).fetchall())
    in_ab = sum(1 for _, _, p in rows if p in ("A", "B"))
    sample_note = None
    if hn and period is None and in_ab < n and set(hper) <= {"A", "B"}:
        sample_note = (f"사람 검증 표본 {hn}건은 모두 묶음 A·B에서 뽑았습니다. 이 범위 {n:,}건 중 묶음 A·B 밖 {n - in_ab:,}건은 "
                       "표본에 없어, 이 범위 전체의 검증으로는 한계가 있습니다")
    over = {}
    for t in auto_top3:
        if hn and hc.get(t):
            over[t] = round((cnt[t] / n) / (hc[t] / hn), 2)
    summ = {}
    if summary and scope_key:
        for r in summary.get("results", []):
            if r.get("scope") == scope_key and r.get("type") in auto_top3:
                summ[r["type"]] = {"basis_n": r["n"], "kept": r["kept"], "removed_n": len(r.get("removed", []))}
    return {
        "game": g.key, "total": n, "basis": "자동 분석 = 키워드 기준선(모든 리뷰) · 검증 = 사람이 확정·수정한 리뷰",
        "auto": {"counts": dict(cnt), "rates": {t: round(c / n, 4) for t, c in cnt.items()} if n else {},
                 "ranked": auto, "top3": auto_top3},
        "terms": {t: terms.get(t, Counter()).most_common(top_terms) for t, _ in auto[:5]},
        "human": {"denominator": hn, "counts": hc, "order": h_order, "top3": h_top3, "min_n": min_n,
                  "short": [t for t in h_top3 if hc.get(t, 0) < min_n]},
        "check": {"set_match": bool(hn) and set(auto_top3) == set(h_top3),
                  "order_match": bool(hn) and auto_top3 == h_top3, "sample_note": sample_note},
        "overcount": over,
        "summary": {"available": bool(summ), "items": summ,
                    "check": (summary or {}).get("check") if summ else None},
    }


LLM_DONE = ("auto_confirmed", "pending_review", "on_hold")  # 분류실패(failed)·결과 없음은 뺀다


def llm_auto(con, g: Game, min_n: int, period=None, start=None, end=None, accuracy: dict | None = None) -> dict:
    """참고 비교(15주차): LLM 참고 라벨을 그대로 확정했다면의 순위. 공식 순위·DB 에는 쓰지 않는다.

    - LLM 쪽: 고른 기간에서 LLM 이 분류한 리뷰 전부(분류실패 제외)의 라벨을 세고, 같은 최소 표본(n≥min_n)으로 순위를 낸다.
    - 사람 쪽: 같은 기간에 사람이 확정·수정한 리뷰의 유형별 건수(지금은 대부분 무작위로 뽑은 시험셋). 표본 부족 유형도 건수 순으로 보여 준다.
    - 사람 표본 상위 3 중 LLM 상위 3에 없는 유형(빠짐)과 그 반대(끼어듦)를 돌려준다.
    """
    w, a = _where(period, start, end)
    ids = [r[0] for r in con.execute(f"SELECT review_id FROM current WHERE {w}", a).fetchall()]
    done = [i for i in ids if (g.ref.get(i, {}).get("llm_status") or "") in LLM_DONE]
    if not done:
        return {"available": False, "reason": "이 게임·기간에는 LLM 참고 라벨이 없습니다"}
    lc = Counter(t for i in done for t in (g.ref[i].get("llm_labels") or "").split(";") if t in TYPES9)
    rk = ranking(dict(lc), min_n)
    llm_top3 = [t for t, _ in rk["ranked"][:3]]
    hn, hc = counts(con, HUMAN, period, start, end)
    h_order = sorted(((t, hc.get(t, 0)) for t in TYPES9 if hc.get(t, 0) > 0), key=lambda x: (-x[1], x[0]))
    h_top3 = [t for t, _ in h_order[:3]]
    return {
        "available": True,
        "note": "참고용 비교 — 공식 순위(사람이 확인한 리뷰)에는 쓰지 않습니다(14단계 결정)",
        "llm": {"denominator": len(done), "skipped_failed": sum(1 for i in ids if (g.ref.get(i, {}).get("llm_status") == "failed")),
                "counts": dict(lc), "rates": {t: round(c / len(done), 4) for t, c in lc.items()},
                "ranked": rk["ranked"], "top3": llm_top3},
        "human": {"denominator": hn, "counts": hc, "rates": {t: round(c / hn, 4) for t, c in hc.items()} if hn else {},
                  "order": h_order, "top3": h_top3, "min_n": min_n,
                  "short": [t for t in h_top3 if hc.get(t, 0) < min_n]},
        "missing_in_llm": [t for t in h_top3 if t not in llm_top3] if hn else [],
        "extra_in_llm": [t for t in llm_top3 if t not in h_top3] if hn else [],
        "accuracy": accuracy,
    }


def _item(row, g: Game, kc) -> dict:
    rid, status, labels, model_labels, day, language = row
    text = g.text.get(rid, "")
    ref = g.ref.get(rid, {})
    return {"review_id": rid, "day": str(day), "language": language, "status": status,
            "status_ko": STATUS_KO.get(status, status), "labels": [t for t in labels.split(";") if t],
            "keyword_labels": [t for t in model_labels.split(";") if t],
            "keyword_terms": matched_terms(kc, text) if text else {},
            "llm_labels": [t for t in (ref.get("llm_labels") or "").split(";") if t],
            "llm_status": ref.get("llm_status") or "", "llm_evidence": ref.get("llm_evidence") or "",
            "llm_evidence_ok": ref.get("llm_evidence_ok"), "text": text}


def evidence(con, g: Game, kc, type_id: str, period=None, start=None, end=None, limit=20, offset=0) -> dict:
    """② 근거 상세: 그 유형 라벨이 붙은 리뷰 목록. 사람이 검토한 리뷰를 먼저 보여 준다."""
    w, a = _where(period, start, end)
    cond = f"{w} AND list_contains(string_split(labels, ';'), ?) AND status <> 'failed'"
    total = con.execute(f"SELECT count(*) FROM current WHERE {cond}", a + [type_id]).fetchone()[0]
    rows = con.execute(f"""SELECT review_id, status, labels, model_labels, day, language FROM current WHERE {cond}
        ORDER BY (status IN ('human_confirmed','human_corrected')) DESC, day DESC, review_id LIMIT ? OFFSET ?""",
                       a + [type_id, limit, offset]).fetchall()
    return {"type": type_id, "total": total, "items": [_item(r, g, kc) for r in rows]}


def queue(con, g: Game, kc, period=None, start=None, end=None, limit=20, offset=0) -> dict:
    """③ 검토 큐: 고른 기간의 검토대기만(A7). 키워드가 하나도 안 걸린 리뷰를 먼저 보여 준다."""
    w, a = _where(period, start, end)
    cond = f"{w} AND status = 'pending_review'"
    total = con.execute(f"SELECT count(*) FROM current WHERE {cond}", a).fetchone()[0]
    rows = con.execute(f"""SELECT review_id, status, labels, model_labels, day, language FROM current WHERE {cond}
        ORDER BY (labels = '') DESC, day DESC, review_id LIMIT ? OFFSET ?""", a + [limit, offset]).fetchall()
    return {"total": total, "items": [_item(r, g, kc) for r in rows]}


def review_action(con, g: Game, min_n: int, review_id: str, action: str, worker: str, labels=None,
                  note: str = "", period=None, start=None, end=None) -> dict:
    """검토 결과를 이력에 남기고, 고른 기간 집계의 전후 차이를 돌려준다(AT-01·03·05)."""
    before = dashboard(con, g, min_n, period, start, end)
    ev = record_review(con, review_id, action, worker, labels=labels, note=note)
    after = dashboard(con, g, min_n, period, start, end)
    delta = []
    for b, x in zip(before["types"], after["types"]):
        d = {k: x[k] - b[k] for k in ("confirmed", "provisional", "pending")}
        if any(d.values()):
            delta.append({"type": b["type"], **d})
    st = {s: after["status"].get(s, 0) - before["status"].get(s, 0)
          for s in set(before["status"]) | set(after["status"])}
    return {"event": {k: (str(v) if v is not None else None) for k, v in ev.items()},
            "delta_types": delta, "delta_status": {k: v for k, v in st.items() if v},
            "badge_before": before["badge"]["label"], "badge_after": after["badge"]["label"],
            "dashboard": after}


def recent_events(con, limit: int = 10) -> list[dict]:
    rows = con.execute("""SELECT event_id, review_id, action, labels, worker, at_ts, prev_status, prev_labels, note
        FROM review_events ORDER BY event_id DESC LIMIT ?""", [limit]).fetchall()
    keys = ("event_id", "review_id", "action", "labels", "worker", "at", "prev_status", "prev_labels", "note")
    return [{k: (v.isoformat() + "Z" if k == "at" and v is not None else v) for k, v in zip(keys, r)} for r in rows]


def try_review(text: str, kc, llm=None) -> dict:
    """새 리뷰 넣어 보기: 키워드 잠정 라벨 + 근거 낱말, 가능하면 LLM 참고 라벨·근거. 집계에는 넣지 않는다."""
    terms = matched_terms(kc, text)
    out = {"keyword_labels": sorted(terms), "keyword_terms": terms, "status": "pending_review",
           "status_ko": STATUS_KO["pending_review"], "saved": False, "llm": None}
    if llm is not None:
        rec = llm(text)
        out["llm"] = {k: rec.get(k) for k in ("labels", "status", "evidence_span", "evidence_ok", "confidence",
                                              "sarcasm_suspected", "error_code", "latency_ms", "trace_id",
                                              "langfuse_trace_id", "prompt_version", "model")}
    return out


SAFE_ID = re.compile(r"^[0-9]{1,20}$")
