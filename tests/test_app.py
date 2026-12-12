"""13주차 화면 API: 상태 확인·422·요청 ID와 인수 테스트 AT-01~07 (합성 데이터)."""
import csv
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reviewtrace.aggregate import connect, load_pred, record_review  # noqa: E402
from reviewtrace.app import create_app  # noqa: E402
from reviewtrace.baseline_keywords import KeywordClassifier  # noqa: E402
from reviewtrace.kwbatch import FaultInjector, read_state, run, write_state  # noqa: E402
from reviewtrace.provisional import PRED_FIELDS  # noqa: E402
from reviewtrace.service import Game  # noqa: E402

KC = KeywordClassifier(ROOT / "config" / "keywords_v1.json", min_hits=1)
CFG = {"min_sample": 30, "worker": "장민수", "summary_game": "g", "type_names": {f"T{i:02d}": "" for i in range(1, 11)}}


def make_game(tmp_path, spec, period="A", key="g"):
    """spec: [(개수, 키워드 라벨)] → 모두 검토대기(잠정)인 게임."""
    rows, text, i = [], {}, 0
    for n, labels in spec:
        for _ in range(n):
            i += 1
            rid = str(1000 + i)
            rows.append({f: "" for f in PRED_FIELDS} | {
                "review_id": rid, "period": period, "day": f"2025-10-{10 + i % 20:02d}", "language": "english",
                "labels": labels, "status": "pending_review", "sarcasm_suspected": 0, "evidence_ok": 0, "schema_ok": 1})
            text[rid] = "the boss is too hard and the price is too expensive"
    p = tmp_path / f"{key}.csv"
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PRED_FIELDS)
        w.writeheader()
        w.writerows(rows)
    db = tmp_path / f"{key}.duckdb"
    con = connect(db)
    load_pred(con, p, "kw")
    con.close()
    return Game(key=key, name="테스트 게임", db_path=db, state_path=tmp_path / f"state_{key}.json", text=text,
                ref={r["review_id"]: {"llm_labels": "T06", "llm_status": "auto_confirmed", "llm_evidence": "too hard",
                                      "llm_evidence_ok": True} for r in rows},
                periods={"A": ("2025-10-01", "2025-10-31")},
                fallback_success={"run_id": "kw", "finished_at": "2026-12-09T00:00:00+00:00", "rows": len(rows), "missing": 0})


def ids(g, labels):
    con = connect(g.db_path)
    out = [r[0] for r in con.execute("SELECT review_id FROM current WHERE labels = ? AND status = 'pending_review' ORDER BY review_id", [labels]).fetchall()]
    con.close()
    return out


def human_confirm(g, rids):
    con = connect(g.db_path)
    for r in rids:
        record_review(con, r, "human_confirmed", "장민수")
    con.close()


SUMMARY = {"results": [{"scope": "A", "type": "T03", "n": 50, "kept": [{"text": "요약", "review_ids": ["1001"]}],
                        "removed": [{"text": "x", "review_ids": []}]}],
           "check": {"checked": 34, "faithful": 28, "rate": 0.8235, "target": 0.95, "met": False, "removed": 8, "generated": 42},
           "note": "보조"}


def client(games, llm=None):
    return TestClient(create_app(CFG, {g.key: g for g in games}, KC, llm=llm, summary=SUMMARY))


# --- API 계약 (9주차) ---

def test_health_and_request_id(tmp_path):
    c = client([make_game(tmp_path, [(3, "T03")])])
    r = c.get("/health", headers={"X-Request-ID": "demo-123"})
    assert r.status_code == 200 and r.headers["X-Request-ID"] == "demo-123"
    h = r.json()
    assert h["status"] == "ok" and h["games"]["g"]["reviews"] == 3 and h["games"]["g"]["batch"]["state"] == "정상"
    assert len(c.get("/health", headers={"X-Request-ID": "bad id!"}).headers["X-Request-ID"]) == 32


@pytest.mark.parametrize("method,path,body", [
    ("get", "/api/dashboard?game=g&period=C", None),
    ("get", "/api/dashboard?game=g&start=2025/10/01", None),
    ("get", "/api/evidence?game=g&type=T11", None),
    ("get", "/api/queue?game=g&limit=500", None),
    ("post", "/api/review", {"game": "g", "review_id": "1001", "action": "delete"}),
    ("post", "/api/review", {"game": "g", "review_id": "abc", "action": "human_confirmed"}),
    ("post", "/api/try", {"text": "짧음"}),
])
def test_invalid_input_is_422_with_code(tmp_path, method, path, body):
    c = client([make_game(tmp_path, [(3, "T03")])])
    r = getattr(c, method)(path, **({"json": body} if body is not None else {}))
    assert r.status_code == 422
    j = r.json()
    assert j["error"]["code"] == "invalid_input" and j["request_id"] == r.headers["X-Request-ID"]


def test_business_errors(tmp_path):
    c = client([make_game(tmp_path, [(3, "T03")])])
    assert c.get("/api/dashboard?game=zzz").json()["error"]["code"] == "unknown_game"
    r = c.post("/api/review", json={"game": "g", "review_id": "999999", "action": "human_confirmed"})
    assert r.status_code == 404 and r.json()["error"]["code"] == "review_not_found"
    r = c.post("/api/review", json={"game": "g", "review_id": "1001", "action": "human_corrected"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "labels_required"
    r = c.post("/api/review", json={"game": "g", "review_id": "1001", "action": "human_corrected", "labels": ["T99"]})
    assert r.status_code == 422


# --- 인수 테스트 (기획서 부록 C1) ---

def test_at01_corrected_adds_type(tmp_path):
    g = make_game(tmp_path, [(35, "T03"), (1, "T04")])
    c = client([g])
    rid = ids(g, "T04")[0]
    r = c.post("/api/review", json={"game": "g", "review_id": rid, "action": "human_corrected",
                                    "labels": ["T04", "T05"], "period": "A"}).json()
    d = {x["type"]: x for x in r["delta_types"]}
    assert d["T05"]["confirmed"] == 1 and d["T04"]["confirmed"] == 1 and d["T04"]["pending"] == -1
    assert r["delta_status"] == {"pending_review": -1, "human_corrected": 1}
    assert r["event"]["prev_status"] == "pending_review" and r["event"]["prev_labels"] == "T04"
    ev = c.get("/api/events?game=g").json()[0]
    assert ev["worker"] == "장민수" and ev["action"] == "human_corrected" and ev["labels"] == "T04;T05"


def test_at02_and_at03_badge(tmp_path):
    g = make_game(tmp_path, [(60, "T03"), (40, "T07"), (35, "T06"), (45, "T08")])
    human_confirm(g, ids(g, "T03") + ids(g, "T07") + ids(g, "T06"))
    c = client([g])
    d = c.get("/api/dashboard?game=g&period=A").json()
    assert d["badge"]["label"] == "순위 미확정" and "구성 다름" in d["badge"]["reasons"]  # AT-02
    assert d["conclusion"].startswith("결론 보류")
    res = [c.post("/api/review", json={"game": "g", "review_id": rid, "action": "human_confirmed", "period": "A"}).json()
           for rid in ids(g, "T08")]  # AT-03: 3위 후보 유형의 검토대기를 모두 사람확정
    flips = [i for i, r in enumerate(res) if r["badge_before"] != r["badge_after"]]
    assert len(flips) == 1 and res[flips[0]]["badge_after"] == "순위 확정"
    assert flips[0] == 35  # T08 확정 36건째에 T06(35)을 넘어서 3·4위 동률이 풀린다
    d = c.get("/api/dashboard?game=g&period=A").json()
    assert d["conclusion"] == "사람 검토 기준 상위 3: T03, T08, T07"


def test_at05_on_hold(tmp_path):
    g = make_game(tmp_path, [(40, "T03"), (2, "T02")])
    human_confirm(g, ids(g, "T03"))
    c = client([g])
    before = c.get("/api/dashboard?game=g&period=A").json()
    r = c.post("/api/review", json={"game": "g", "review_id": ids(g, "T02")[0], "action": "on_hold", "period": "A"}).json()
    after = r["dashboard"]
    t = lambda d, k: {x["type"]: x for x in d["types"]}["T02"][k]  # noqa: E731
    assert t(after, "confirmed") == t(before, "confirmed") == 0
    assert t(after, "provisional") == t(before, "provisional") == 2
    assert r["delta_status"] == {"pending_review": -1, "on_hold": 1}
    assert r["badge_before"] == r["badge_after"]


def test_at06_insufficient_and_removed_sentences(tmp_path):
    g = make_game(tmp_path, [(40, "T03"), (12, "T09")])
    human_confirm(g, ids(g, "T03") + ids(g, "T09"))
    c = client([g])
    d = c.get("/api/dashboard?game=g&period=A").json()
    row = {x["type"]: x for x in d["types"]}["T09"]
    assert row["state"] == "표본 부족 n=12" and all(t != "T09" for t, _ in d["confirmed_ranked"])
    s = c.get("/api/summary?game=g&period=A&type=T03").json()
    assert s["items"][0]["removed_n"] == 1 and s["check"]["removed"] == 8 and s["check"]["met"] is False


def items_for(n):
    return [{"review_id": str(5000 + i), "review": "too hard boss" if i % 2 else "crash bug", "language": "english",
             "day": "2025-10-20", "period": "묶음 밖"} for i in range(n)]


def fresh_game(tmp_path):
    return Game(key="sub", name="보조 게임", db_path=tmp_path / "sub.duckdb", state_path=tmp_path / "state_sub.json")


def test_at04_failure_keeps_last_success_and_resume_has_no_missing(tmp_path):
    g = fresh_game(tmp_path)
    first = run(items_for(3), KC, game="sub", run_id="kw-sub", run_dir=tmp_path / "r1", state_path=g.state_path,
                db_path=g.db_path)  # 첫 성공(3건)
    assert first["status"] == "success"
    items = items_for(20)
    st = run(items, KC, game="sub", run_id="kw-sub", run_dir=tmp_path / "r2", state_path=g.state_path,
             db_path=g.db_path, fault=FaultInjector(8), sleep=lambda s: None)
    assert st["status"] == "failed" and st["error_code"] == "provider_http_429" and st["failed_at"] and st["done"] == 7
    c = client([g])
    d = c.get("/api/dashboard?game=sub").json()
    assert d["batch"]["state"] == "장애" and d["batch"]["failed_at"] == st["failed_at"]
    assert d["total"] == 3 and d["batch"]["last_success"] == first["last_success"]  # 직전 성공 결과 유지
    st2 = run(items, KC, game="sub", run_id="kw-sub", run_dir=tmp_path / "r2", state_path=g.state_path, db_path=g.db_path)
    assert st2["status"] == "success" and st2["resumed_from"] == 7 and st2["last_success"]["missing"] == 0
    d = c.get("/api/dashboard?game=sub").json()
    assert d["total"] == 20 and d["batch"]["state"] == "정상"
    con = connect(g.db_path)
    assert {r[0] for r in con.execute("SELECT review_id FROM pred").fetchall()} == {it["review_id"] for it in items}
    con.close()


def test_at04_llm_provider_error_stops_batch(tmp_path):
    def llm(it):
        return {"labels": [], "status": "failed", "error_code": "provider_timeout"}
    st = run(items_for(4), KC, game="sub", run_id="kw", run_dir=tmp_path / "r", state_path=tmp_path / "s.json",
             db_path=tmp_path / "x.duckdb", llm=llm)
    assert st["status"] == "failed" and st["error_code"] == "provider_timeout" and not (tmp_path / "x.duckdb").exists()


def test_at07_running_shows_progress_then_updates(tmp_path):
    g = fresh_game(tmp_path)
    first = run(items_for(3), KC, game="sub", run_id="kw-sub", run_dir=tmp_path / "r1", state_path=g.state_path, db_path=g.db_path)
    write_state(g.state_path, read_state(g.state_path) | {"status": "running", "done": 59, "total": 100})
    c = client([g])
    d = c.get("/api/dashboard?game=sub").json()
    assert d["batch"]["state"] == "대기" and d["batch"]["progress"] == 59.0 and d["total"] == 3
    seen = []
    st = run(items_for(10), KC, game="sub", run_id="kw-sub", run_dir=tmp_path / "r2", state_path=g.state_path,
             db_path=g.db_path, delay=0.01, sleep=lambda s: seen.append(read_state(g.state_path)["status"]))
    assert "running" in seen and st["status"] == "success"
    d = c.get("/api/dashboard?game=sub").json()
    assert d["batch"]["state"] == "정상" and d["total"] == 10
    assert d["batch"]["last_success"]["finished_at"] >= first["last_success"]["finished_at"]


# --- 화면 데이터 ---

def test_queue_scope_and_order(tmp_path):
    g = make_game(tmp_path, [(3, "T03"), (2, "")])
    human_confirm(g, ids(g, "T03")[:1])
    c = client([g])
    q = c.get("/api/queue?game=g&period=A").json()
    assert q["total"] == 4 and q["items"][0]["keyword_labels"] == [] and q["items"][0]["text"]
    assert c.get("/api/queue?game=g&period=B").json()["total"] == 0  # 고른 기간 밖은 큐에 없다
    e = c.get("/api/evidence?game=g&period=A&type=T03").json()
    assert e["total"] == 3 and e["items"][0]["status"] == "human_confirmed"
    it = e["items"][1]
    assert it["keyword_terms"]["T03"] and it["llm_labels"] == ["T06"] and it["llm_evidence"] == "too hard"


def test_try_is_not_saved(tmp_path):
    g = make_game(tmp_path, [(3, "T03")])
    c = client([g], llm=lambda text: {"labels": ["T03"], "status": "auto_confirmed", "evidence_span": "too hard",
                                      "evidence_ok": True, "error_code": None})
    r = c.post("/api/try", json={"text": "The boss is too hard and runbacks are long."}).json()
    assert r["keyword_labels"] == ["T03"] and r["llm"]["labels"] == ["T03"] and r["saved"] is False
    assert c.post("/api/try", json={"text": "The boss is too hard.", "use_llm": False}).json()["llm"] is None
    assert c.get("/health").json()["games"]["g"]["reviews"] == 3


def test_no_result_yet(tmp_path):
    g = Game(key="n", name="없음", db_path=tmp_path / "none.duckdb", state_path=tmp_path / "s.json")
    c = client([g])
    r = c.get("/api/dashboard?game=n")
    assert r.status_code == 409 and r.json()["error"]["code"] == "no_result_yet"
