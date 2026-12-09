"""13주차: 인수 테스트 AT-01~07 을 실제 데이터로 확인한다.  python scripts/w13_at_check.py

- 실제 집계 DB(reviewtrace_v2.duckdb)는 건드리지 않는다. 임시 폴더에 복사본을 만들어 화면 API(FastAPI)로 조작한다.
- AT-03 은 '3위 후보 유형의 검토대기를 모두 사람확정'을 복사본에서 자동으로 흉내 낸다(실제 사람 검토가 아니다).
- AT-04·07 은 보조 게임(센고쿠) 배치를 임시 폴더에서 돌린다. AT-04 는 장애 주입(429)으로 확인한다.
- 원문은 메모리에서만 쓰고, 결과(logs/at_results.log)에는 리뷰 ID·건수·상태만 남긴다.
"""
import hashlib
import json
import shutil
import sys
import tempfile
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fastapi.testclient import TestClient  # noqa: E402

from reviewtrace.app import create_app, load_summary  # noqa: E402
from reviewtrace.baseline_keywords import KeywordClassifier  # noqa: E402
from reviewtrace.games import build_games, load_items  # noqa: E402
from reviewtrace.kwbatch import FaultInjector, read_state, run, write_state  # noqa: E402

lines, results = [], {}


def log(m=""):
    print(m, flush=True)
    lines.append(m)


def check(at, ok, detail):
    results[at] = ok
    log(f"{at} {'PASS' if ok else 'FAIL'} — {detail}")


def main():
    cfg = json.loads((ROOT / "config" / "service_v1.json").read_text(encoding="utf-8"))
    cfg["type_names"] = {t["id"]: t["name"] for t in json.loads((ROOT / "config" / "types.json").read_text(encoding="utf-8"))["types"]}
    params = json.loads((ROOT / "data" / "baseline" / "baseline_params.json").read_text(encoding="utf-8"))["A"]
    kw = ROOT / "config" / "keywords_v1.json"
    assert hashlib.sha256(kw.read_bytes()).hexdigest()[:16] == params["sha256_16"]
    kc = KeywordClassifier(kw, min_hits=params["min_hits"])
    tmp = Path(tempfile.mkdtemp(prefix="rt_at_"))
    real = build_games(ROOT, cfg)
    main_g = real["silksong"]
    shutil.copy(main_g.db_path, tmp / "main.duckdb")
    g = replace(main_g, db_path=tmp / "main.duckdb", state_path=tmp / "state_main.json")
    sub_g = replace(real["sengoku"], db_path=tmp / "sub.duckdb", state_path=tmp / "state_sub.json", ref={})
    c = TestClient(create_app(cfg, {"silksong": g, "sengoku": sub_g}, kc, summary=load_summary(ROOT)))
    log(f"# 인수 테스트 AT-01~07 (실제 데이터, {datetime.now(timezone.utc).isoformat(timespec='seconds')})")
    log(f"# 주 게임 DB 복사본 · 보조 게임 배치는 임시 폴더 · 최소 표본 {cfg['min_sample']}")
    H = {"X-Request-ID": "at-check"}

    def dash(period):
        return c.get(f"/api/dashboard?game=silksong&period={period}", headers=H).json()

    def post(body):
        r = c.post("/api/review", json={"game": "silksong", **body}, headers=H)
        assert r.status_code == 200, r.text
        return r.json()

    def pending(period, pred):
        q = c.get(f"/api/queue?game=silksong&period={period}&limit=50", headers=H).json()
        off = 0
        while True:
            for it in q["items"]:
                if pred(it):
                    return it
            off += 50
            if off >= q["total"]:
                return None
            q = c.get(f"/api/queue?game=silksong&period={period}&limit=50&offset={off}", headers=H).json()

    # AT-01 검토대기 1건(가격·과금, 다중 불만)을 사람수정으로 서버·네트워크 추가
    it = pending("A", lambda x: "T04" in x["keyword_labels"] and len(x["keyword_labels"]) >= 2) or \
        pending("A", lambda x: "T04" in x["keyword_labels"]) or pending("A", lambda x: x["keyword_labels"])
    labels = sorted(set(it["keyword_labels"]) | {"T05"})
    r = post({"review_id": it["review_id"], "action": "human_corrected", "labels": labels, "period": "A"})
    d = {x["type"]: x for x in r["delta_types"]}
    ok = (all(d.get(t, {}).get("confirmed") == 1 for t in labels)
          and r["delta_status"].get("pending_review") == -1 and r["event"]["prev_status"] == "pending_review")
    conf = ", ".join(f"{t} {d.get(t, {}).get('confirmed', 0):+d}" for t in labels)
    check("AT-01", ok, f"#{it['review_id']} 키워드 {'·'.join(it['keyword_labels'])} → 사람수정 {'·'.join(labels)}: "
          f"확정 기준 {conf}, "
          f"검토대기 {r['delta_status'].get('pending_review')} · 이력: 작업자·시각·이전 값({r['event']['prev_status']} [{r['event']['prev_labels']}])")

    # AT-02 두 집계 상위 3이 다른 데이터로 화면 열기
    b = dash("B")
    ok = b["badge"]["label"] == "순위 미확정" and b["conclusion"].startswith("결론 보류")
    check("AT-02", ok, f"묶음 B: {b['badge']['label']} ({', '.join(b['badge']['reasons'])}) · '{b['conclusion']}' · "
          f"사람 검토 상위 {[t for t, _ in b['confirmed_ranked'][:3]]} / 잠정 상위 {[t for t, _ in b['provisional_ranked']]}")

    # AT-03 3위 후보 유형의 검토대기를 모두 사람확정 → 두 집계 상위 3 일치 → 순위 확정 (복사본에서 자동 흉내)
    a = dash("A")
    top = [t for t, _ in a["provisional_ranked"]]
    q = c.get("/api/queue?game=silksong&period=A&limit=50", headers=H).json()
    cand, off = [], 0
    while True:
        cand += [x["review_id"] for x in q["items"] if set(x["keyword_labels"]) & set(top)]
        off += 50
        if off >= q["total"]:
            break
        q = c.get(f"/api/queue?game=silksong&period=A&limit=50&offset={off}", headers=H).json()
    flip, last = None, None
    for i, rid in enumerate(cand, 1):
        last = post({"review_id": rid, "action": "human_confirmed", "period": "A"})
        if last["badge_after"] == "순위 확정":
            flip = i
            break
    a2 = dash("A")
    ok = flip is not None and a2["badge"]["label"] == "순위 확정"
    check("AT-03", ok, f"묶음 A 잠정 상위 {top}가 붙은 검토대기 {len(cand)}건을 차례로 사람확정 → "
          + (f"{flip}건째에 '순위 확정', 결론 '{a2['conclusion']}'" if flip else "끝까지 순위 미확정"))

    # AT-05 검토대기 1건 보류
    before = dash("B")
    it = pending("B", lambda x: x["keyword_labels"])
    r = post({"review_id": it["review_id"], "action": "on_hold", "period": "B", "note": "원문 확인 필요"})
    after = r["dashboard"]
    tb = {x["type"]: x for x in before["types"]}
    ta = {x["type"]: x for x in after["types"]}
    ok = (all(tb[t]["confirmed"] == ta[t]["confirmed"] and tb[t]["provisional"] == ta[t]["provisional"] for t in tb)
          and r["delta_status"] == {"pending_review": -1, "on_hold": 1} and r["badge_before"] == r["badge_after"])
    check("AT-05", ok, f"#{it['review_id']} 보류: 확정 기준·전체 포함 건수 그대로, 보류 +1, 배지 {r['badge_before']} → {r['badge_after']}")

    # AT-06 근거 없음: n<30 유형, 인용 검증 실패 문장
    b = dash("B")
    short = [(x["type"], x["confirmed"]) for x in b["types"] if x["state"].startswith("표본 부족")]
    ranked = {t for t, _ in b["confirmed_ranked"]}
    s = c.get("/api/summary?game=silksong&period=ALL", headers=H).json()
    ok = bool(short) and not ranked & {t for t, _ in short} and s["check"]["removed"] > 0
    check("AT-06", ok, f"묶음 B 표본 부족 {', '.join(f'{t} n={n}' for t, n in short)} → 순위 제외 · "
          f"인용 요약 제거 문장 {s['check']['removed']}/{s['check']['generated']} 표시(전체 기간 유형별 {[x['removed_n'] for x in s['items']]})")

    # AT-04 배치 중 API 오류(429) → 직전 성공 결과 유지, 실패 시각 표시, 재시도 시 누락 0건
    items, _ = load_items(ROOT, "sub")
    first = run(items[:300], kc, game="sengoku", run_id="at-sub", run_dir=tmp / "r1", state_path=sub_g.state_path,
                db_path=sub_g.db_path)
    st = run(items, kc, game="sengoku", run_id="at-sub", run_dir=tmp / "r2", state_path=sub_g.state_path,
             db_path=sub_g.db_path, fault=FaultInjector(500))
    d = c.get("/api/dashboard?game=sengoku", headers=H).json()
    held = d["total"] == 300 and d["batch"]["state"] == "장애" and d["batch"]["failed_at"] == st["failed_at"]
    st2 = run(items, kc, game="sengoku", run_id="at-sub", run_dir=tmp / "r2", state_path=sub_g.state_path,
              db_path=sub_g.db_path)
    d2 = c.get("/api/dashboard?game=sengoku", headers=H).json()
    ok = (first["status"] == "success" and st["status"] == "failed" and held and st2["status"] == "success"
          and st2["last_success"]["missing"] == 0 and d2["total"] == len(items))
    check("AT-04", ok, f"보조 게임 {len(items)}건 배치 중 500번째에서 {st['error_code']}: 화면 '장애'·실패 시각 {st['failed_at']}·"
          f"직전 성공 {d['total']}건 유지 → 다시 실행: {st2['resumed_from']}건부터 이어서 성공, 누락 {st2['last_success']['missing']}건, 화면 {d2['total']}건")

    # AT-07 배치 진행 중 화면 → 직전 성공 결과 + 진행률, 완료 후 수치·배치 시각 갱신
    prev = read_state(sub_g.state_path)
    write_state(sub_g.state_path, prev | {"status": "running", "done": 456, "total": 773})
    d = c.get("/api/dashboard?game=sengoku", headers=H).json()
    showing = d["batch"]["state"] == "대기" and d["batch"]["progress"] == 59.0 and d["total"] == len(items)
    shutil.rmtree(tmp / "r3", ignore_errors=True)
    st3 = run(items, kc, game="sengoku", run_id="at-sub", run_dir=tmp / "r3", state_path=sub_g.state_path, db_path=sub_g.db_path)
    d3 = c.get("/api/dashboard?game=sengoku", headers=H).json()
    ok = showing and d3["batch"]["state"] == "정상" and d3["batch"]["last_success"]["finished_at"] >= prev["last_success"]["finished_at"]
    check("AT-07", ok, f"진행 중 59%(456/773) 표시·수치는 직전 성공 {d['total']}건 → 완료 후 '정상', 배치 시각 "
          f"{prev['last_success']['finished_at']} → {d3['batch']['last_success']['finished_at']}")

    # API 계약 요약(9주차)
    h = c.get("/health", headers=H)
    bad = c.get("/api/dashboard?game=silksong&period=C", headers=H)
    log(f"API /health {h.status_code} {h.json()['status']} · 잘못된 기간 {bad.status_code} {bad.json()['error']['code']} · "
        f"요청 ID 반환 {h.headers.get('X-Request-ID') == 'at-check'}")
    n_ok = sum(results.values())
    log(f"결과: {n_ok}/{len(results)} 통과")
    (ROOT / "logs" / "at_results.log").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    shutil.rmtree(tmp, ignore_errors=True)
    print("완료: logs/at_results.log")


if __name__ == "__main__":
    main()
