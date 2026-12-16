"""15주차 첫 화면: 모든 리뷰의 자동 분석 + 사람 검증 표본 비교(/api/overview). 공식 순위·DB 는 바뀌지 않아야 한다."""
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
from reviewtrace.aggregate import connect, record_review  # noqa: E402
from reviewtrace.app import create_app  # noqa: E402
from test_app import CFG, KC, human_confirm, ids, make_game  # noqa: E402

SUMM = {"results": [{"scope": "A", "type": "T03", "n": 70, "kept": [{"text": "보스 뒤 달리기가 길다", "review_ids": ["1001"]}],
                     "removed": []},
                    {"scope": "ALL", "type": "T07", "n": 20, "kept": [], "removed": []}],
        "check": {"checked": 34, "faithful": 28, "rate": 0.8235, "target": 0.95, "met": False, "removed": 8, "generated": 42},
        "note": "보조"}


def setup(tmp_path):
    g = make_game(tmp_path, [(50, "T03"), (20, "T03;T07"), (15, "T08"), (5, "")])
    t03, t0307, t08 = ids(g, "T03"), ids(g, "T03;T07"), ids(g, "T08")
    human_confirm(g, t03[:40] + t0307[:10] + t08[:12])
    con = connect(g.db_path)
    record_review(con, t03[45], "human_corrected", "장민수", labels=["T06"])  # 사람이 고쳐도 자동 분석 건수는 그대로
    con.close()
    return g, TestClient(create_app(CFG, {g.key: g}, KC, summary=SUMM))


def n_events(g):
    con = connect(g.db_path)
    n = con.execute("SELECT count(*) FROM review_events").fetchone()[0]
    con.close()
    return n


def test_overview_counts_all_reviews_and_checks_against_human_sample(tmp_path):
    g, c = setup(tmp_path)
    before = c.get("/api/dashboard", params={"game": "g", "period": "A"}).json()
    ev = n_events(g)
    d = c.get("/api/overview", params={"game": "g", "period": "A"}).json()
    assert d["total"] == 90
    assert d["auto"]["counts"] == {"T03": 70, "T07": 20, "T08": 15}      # 키워드 라벨 그대로(사람 수정과 무관)
    assert d["auto"]["top3"] == ["T03", "T07", "T08"]
    assert d["human"]["denominator"] == 63 and d["human"]["counts"]["T06"] == 1
    assert d["human"]["top3"] == ["T03", "T08", "T07"] and d["human"]["short"] == ["T08", "T07"]
    assert d["check"]["set_match"] is True and d["check"]["order_match"] is False
    assert d["overcount"]["T07"] == round((20 / 90) / (10 / 63), 2)
    assert ["hard", 70] in [list(x) for x in d["terms"]["T03"]] and ["too hard", 70] in [list(x) for x in d["terms"]["T03"]]
    assert d["summary"]["available"] and d["summary"]["items"]["T03"]["kept"][0]["text"] == "보스 뒤 달리기가 길다"
    assert d["summary"]["check"]["rate"] == 0.8235
    # 공식 순위·이력 불변
    after = c.get("/api/dashboard", params={"game": "g", "period": "A"}).json()
    assert after["confirmed_ranked"] == before["confirmed_ranked"] and n_events(g) == ev


def test_overview_scope_and_invalid_input(tmp_path):
    g, c = setup(tmp_path)
    rng = c.get("/api/overview", params={"game": "g", "start": "2025-10-01", "end": "2025-10-31"}).json()
    assert rng["total"] == 90 and rng["summary"]["available"] is False   # 직접 입력 기간에는 요약 없음
    allp = c.get("/api/overview", params={"game": "g", "period": "ALL"}).json()
    # T07 은 자동 상위 3 이라 요약 항목이 오지만, 인용 검사에서 문장이 모두 빠진 상태(kept 0)
    assert allp["summary"]["items"]["T07"] == {"basis_n": 20, "kept": [], "removed_n": 0} and "T03" not in allp["summary"]["items"]
    assert c.get("/api/overview", params={"game": "g", "period": "Z"}).status_code == 422
    assert c.get("/api/overview", params={"game": "nope"}).status_code == 404


def test_overview_without_human_sample(tmp_path):
    g = make_game(tmp_path, [(5, "T03"), (3, "T07")], key="h")
    c = TestClient(create_app(CFG, {g.key: g}, KC))
    d = c.get("/api/overview", params={"game": "h", "period": "A"}).json()
    assert d["human"]["denominator"] == 0 and d["check"]["set_match"] is False and d["overcount"] == {}
    assert d["summary"]["available"] is False
