"""15주차 참고 비교: LLM 에 확정을 맡겼다면의 순위(/api/llm_auto). 공식 순위·DB 는 바뀌지 않아야 한다."""
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
from reviewtrace.aggregate import connect  # noqa: E402
from reviewtrace.app import create_app, load_llm_accuracy  # noqa: E402
from test_app import CFG, KC, SUMMARY, human_confirm, ids, make_game  # noqa: E402


def setup(tmp_path):
    # 키워드(잠정) 라벨: 난이도 40, 스토리 20, 콘텐츠 10, 빈 라벨 10 → 사람이 앞의 70건을 그대로 확정
    g = make_game(tmp_path, [(40, "T03"), (20, "T08"), (10, "T07"), (10, "")])
    t03, t08, t07, empty = ids(g, "T03"), ids(g, "T08"), ids(g, "T07"), ids(g, "")
    human_confirm(g, t03 + t08 + t07)
    # LLM 참고 라벨: 스토리를 놓치고(T03 만) UI(T06)를 과하게 고른다. 빈 라벨 중 2건은 분류실패
    for r in t03:
        g.ref[r] = {"llm_labels": "T03;T06", "llm_status": "auto_confirmed"}
    for r in t08:
        g.ref[r] = {"llm_labels": "T03", "llm_status": "auto_confirmed"}
    for r in t07:
        g.ref[r] = {"llm_labels": "T07;T06", "llm_status": "pending_review"}
    for k, r in enumerate(empty):
        g.ref[r] = {"llm_labels": "" if k < 2 else "T06", "llm_status": "failed" if k < 2 else "pending_review"}
    acc = {"g": {"set": "시험셋", "macro_f1": 0.354, "per_type": {"T08": {"predicted": 4, "support": 24, "f1": 0.14}}}}
    return g, TestClient(create_app(CFG, {g.key: g}, KC, summary=SUMMARY, llm_accuracy=acc))


def n_events(g):
    con = connect(g.db_path)
    n = con.execute("SELECT count(*) FROM review_events").fetchone()[0]
    con.close()
    return n


def test_llm_auto_compares_without_touching_official_rank(tmp_path):
    g, c = setup(tmp_path)
    before_dash, before_ev = c.get("/api/dashboard", params={"game": "g", "period": "A"}).json(), n_events(g)
    r = c.get("/api/llm_auto", params={"game": "g", "period": "A"})
    assert r.status_code == 200
    d = r.json()
    assert d["available"] and "공식 순위" in d["note"]
    assert d["llm"]["denominator"] == 78 and d["llm"]["skipped_failed"] == 2
    assert d["llm"]["counts"] == {"T03": 60, "T06": 58, "T07": 10}
    assert d["llm"]["top3"] == ["T03", "T06"]  # n≥30 인 유형만 순위
    assert d["human"]["denominator"] == 70 and d["human"]["top3"] == ["T03", "T08", "T07"]
    assert d["human"]["short"] == ["T08", "T07"]
    assert d["missing_in_llm"] == ["T08", "T07"] and d["extra_in_llm"] == ["T06"]
    assert d["accuracy"]["macro_f1"] == 0.354
    # 공식 순위와 이력은 그대로
    after_dash = c.get("/api/dashboard", params={"game": "g", "period": "A"}).json()
    assert after_dash["confirmed_ranked"] == before_dash["confirmed_ranked"] == [["T03", 40]]
    assert n_events(g) == before_ev


def test_llm_auto_unavailable_and_invalid_input(tmp_path):
    g = make_game(tmp_path, [(5, "T03")], key="s")
    g.ref = {}
    c = TestClient(create_app(CFG, {g.key: g}, KC, summary=SUMMARY))
    d = c.get("/api/llm_auto", params={"game": "s", "period": "ALL"}).json()
    assert d["available"] is False and "LLM" in d["reason"]
    bad = c.get("/api/llm_auto", params={"game": "s", "period": "Z"})
    assert bad.status_code == 422 and bad.json()["error"]["code"] == "invalid_input"
    assert c.get("/api/llm_auto", params={"game": "nope"}).status_code == 404


def test_load_llm_accuracy_reads_error_breakdown():
    acc = load_llm_accuracy(ROOT, "silksong")["silksong"]
    assert round(acc["macro_f1"], 3) == 0.354
    assert acc["per_type"]["T08"]["predicted"] == 4 and acc["per_type"]["T08"]["support"] == 24
