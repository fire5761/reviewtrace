"""13주차 최소 API + 화면 (FastAPI). 실행: python scripts/serve.py → http://127.0.0.1:8000

수업 9주차 API 계약을 최소로 따른다.
- 상태 확인 GET /health (DB·배치 상태·LLM 서버 연결·버전)
- 입력 검증: 잘못된 값은 422 와 오류 코드(invalid_input)로 돌려준다
- 요청 ID: X-Request-ID 를 받거나 만들어 응답 헤더와 오류 본문에 넣는다
- 원문이 화면에 나오므로 127.0.0.1 에만 연다(A8). 원문은 메모리에서만 읽고 로그에 남기지 않는다.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Literal

import duckdb
from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from reviewtrace.aggregate import connect
from reviewtrace.service import (Game, batch_view, dashboard, evidence, llm_auto, overview, queue, recent_events,
                                 review_action, try_review)

SERVICE_VERSION = "svc-v1"
TypeId = Field(pattern=r"^T(0[1-9]|10)$")
DATE = r"^\d{4}-\d{2}-\d{2}$"
RID_HEADER = "X-Request-ID"
log = logging.getLogger("reviewtrace.api")


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


class ReviewIn(BaseModel):
    game: str = Field(min_length=1, max_length=32)
    review_id: str = Field(pattern=r"^[0-9]{1,20}$")
    action: Literal["human_confirmed", "human_corrected", "on_hold"]
    labels: list[str] | None = Field(default=None, max_length=10)
    note: str = Field(default="", max_length=200)
    period: Literal["A", "B", "ALL"] | None = None
    start: str | None = Field(default=None, pattern=DATE)
    end: str | None = Field(default=None, pattern=DATE)


class TryIn(BaseModel):
    text: str = Field(min_length=10, max_length=6000)
    use_llm: bool = True


def _err(status: int, code: str, message: str, rid: str, details=None) -> JSONResponse:
    body = {"error": {"code": code, "message": message}, "request_id": rid}
    if details:
        body["error"]["details"] = details
    return JSONResponse(body, status_code=status, headers={RID_HEADER: rid})


def create_app(cfg: dict, games: dict[str, Game], kc, *, llm=None, llm_probe=None, summary: dict | None = None,
               web_dir: Path | None = None, llm_accuracy: dict | None = None) -> FastAPI:
    app = FastAPI(title="ReviewTrace", version=SERVICE_VERSION)
    lock = threading.Lock()
    min_n, worker = cfg["min_sample"], cfg["worker"]

    @app.middleware("http")
    async def request_id(request: Request, call_next):
        rid = request.headers.get(RID_HEADER, "")
        if not re.fullmatch(r"[A-Za-z0-9-]{1,64}", rid):
            rid = uuid.uuid4().hex
        request.state.rid = rid
        t0 = time.perf_counter()
        resp = await call_next(request)
        resp.headers[RID_HEADER] = rid
        # 접근 기록: 경로·상태·지연만 남긴다(쿼리·본문·원문은 남기지 않는다)
        log.info("rid=%s %s %s %d %.1fms", rid, request.method, request.url.path, resp.status_code,
                 (time.perf_counter() - t0) * 1000)
        return resp

    @app.exception_handler(RequestValidationError)
    async def on_invalid(request: Request, exc: RequestValidationError):
        details = [{"loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]
        return _err(422, "invalid_input", "입력 값이 계약에 맞지 않습니다", request.state.rid, details)

    @app.exception_handler(ApiError)
    async def on_api_error(request: Request, exc: ApiError):
        return _err(exc.status, exc.code, exc.message, request.state.rid)

    @app.exception_handler(StarletteHTTPException)
    async def on_http(request: Request, exc: StarletteHTTPException):
        code = "not_found" if exc.status_code == 404 else f"http_{exc.status_code}"
        return _err(exc.status_code, code, str(exc.detail), getattr(request.state, "rid", uuid.uuid4().hex))

    def game_of(key: str) -> Game:
        if key not in games:
            raise ApiError(404, "unknown_game", f"알 수 없는 게임: {key}")
        return games[key]

    def with_db(g: Game, fn):
        """요청마다 DB 를 열고 닫는다. 배치가 같은 파일에 쓸 수 있게 길게 잡고 있지 않는다."""
        if not Path(g.db_path).exists():
            raise ApiError(409, "no_result_yet", "아직 성공한 배치 결과가 없습니다")
        with lock:
            try:
                con = connect(g.db_path)
            except duckdb.IOException as e:
                raise ApiError(503, "db_busy", "배치가 결과를 쓰는 중입니다. 잠시 뒤 다시 시도하세요") from e
            try:
                return fn(con)
            finally:
                con.close()

    def scope(period, start, end):
        return (None if period in (None, "ALL") else period), start, end

    @app.get("/health")
    def health():
        out = {"status": "ok", "service": SERVICE_VERSION, "versions": cfg.get("versions", {}), "games": {}}
        for k, g in games.items():
            info = {"db": Path(g.db_path).exists(), "texts": len(g.text)}
            if info["db"]:
                try:
                    info["reviews"] = with_db(g, lambda c: c.execute("SELECT count(*) FROM pred").fetchone()[0])
                except ApiError as e:
                    info["error"] = e.code
                    out["status"] = "degraded"
            info["batch"] = batch_view(g)
            out["games"][k] = info
        out["llm"] = llm_probe() if llm_probe else {"reachable": False, "reason": "not_configured"}
        return out

    @app.get("/api/games")
    def list_games():
        return {"games": [{"key": g.key, "name": g.name, "periods": g.periods} for g in games.values()],
                "types": cfg.get("type_names", {}), "min_n": min_n, "worker": worker,
                "llm": llm is not None}

    @app.get("/api/dashboard")
    def get_dashboard(game: str, period: Literal["A", "B", "ALL"] | None = None,
                      start: str | None = Query(None, pattern=DATE), end: str | None = Query(None, pattern=DATE)):
        g = game_of(game)
        p, s, e = scope(period, start, end)
        return with_db(g, lambda c: dashboard(c, g, min_n, p, s, e))

    @app.get("/api/overview")
    def get_overview(game: str, period: Literal["A", "B", "ALL"] | None = None,
                     start: str | None = Query(None, pattern=DATE), end: str | None = Query(None, pattern=DATE)):
        """첫 화면: 모든 리뷰의 자동 분석 결과 + 사람 검증 표본 비교 + 유형별로 많이 나오는 내용(읽기 전용)."""
        g = game_of(game)
        p, s, e = scope(period, start, end)
        key = None if (start or end) else (period or "ALL")
        summ = summary if (summary and game == cfg.get("summary_game")) else None
        return with_db(g, lambda c: overview(c, g, kc, min_n, p, s, e, summary=summ, scope_key=key))

    @app.get("/api/llm_auto")
    def get_llm_auto(game: str, period: Literal["A", "B", "ALL"] | None = None,
                     start: str | None = Query(None, pattern=DATE), end: str | None = Query(None, pattern=DATE)):
        """참고 비교: LLM 에 확정을 맡겼다면의 순위(공식 순위에 쓰지 않음, 읽기 전용)."""
        g = game_of(game)
        p, s, e = scope(period, start, end)
        acc = (llm_accuracy or {}).get(game)
        return with_db(g, lambda c: llm_auto(c, g, min_n, p, s, e, accuracy=acc))

    @app.get("/api/evidence")
    def get_evidence(game: str, type: str = Query(..., pattern=r"^T(0[1-9]|10)$"),
                     period: Literal["A", "B", "ALL"] | None = None,
                     start: str | None = Query(None, pattern=DATE), end: str | None = Query(None, pattern=DATE),
                     limit: int = Query(10, ge=1, le=50), offset: int = Query(0, ge=0)):
        g = game_of(game)
        p, s, e = scope(period, start, end)
        return with_db(g, lambda c: evidence(c, g, kc, type, p, s, e, limit, offset))

    @app.get("/api/queue")
    def get_queue(game: str, period: Literal["A", "B", "ALL"] | None = None,
                  start: str | None = Query(None, pattern=DATE), end: str | None = Query(None, pattern=DATE),
                  limit: int = Query(10, ge=1, le=50), offset: int = Query(0, ge=0)):
        g = game_of(game)
        p, s, e = scope(period, start, end)
        return with_db(g, lambda c: queue(c, g, kc, p, s, e, limit, offset))

    @app.post("/api/review")
    def post_review(body: ReviewIn):
        g = game_of(body.game)
        labels = body.labels
        if body.action == "human_corrected":
            if labels is None:
                raise ApiError(422, "labels_required", "사람수정은 라벨 목록이 필요합니다(불만 없음이면 빈 목록)")
            bad = [t for t in labels if not re.fullmatch(r"T(0[1-9]|10)", t)]
            if bad:
                raise ApiError(422, "invalid_type", f"알 수 없는 유형: {bad}")
        p, s, e = scope(body.period, body.start, body.end)

        def act(c):
            cur = c.execute("SELECT status FROM current WHERE review_id = ?", [body.review_id]).fetchone()
            if cur is None:
                raise ApiError(404, "review_not_found", "리뷰를 찾을 수 없습니다")
            return review_action(c, g, min_n, body.review_id, body.action, worker, labels=labels,
                                 note=body.note, period=p, start=s, end=e)
        return with_db(g, act)

    @app.get("/api/events")
    def get_events(game: str, limit: int = Query(10, ge=1, le=50)):
        g = game_of(game)
        return with_db(g, lambda c: recent_events(c, limit))

    @app.get("/api/summary")
    def get_summary(game: str, period: Literal["A", "B", "ALL"] = "ALL", type: str | None = Query(None, pattern=r"^T(0[1-9]|10)$")):
        game_of(game)
        if not summary or game != cfg.get("summary_game"):
            return {"available": False, "reason": "이 게임은 인용 요약을 만들지 않았습니다"}
        res = [r for r in summary["results"] if r["scope"] == period and (type is None or r["type"] == type)]
        return {"available": True, "note": summary["note"], "check": summary["check"],
                "items": [{"type": r["type"], "basis_n": r["n"], "kept": r["kept"], "removed_n": len(r["removed"])}
                          for r in res]}

    @app.post("/api/try")
    def post_try(body: TryIn):
        return try_review(body.text, kc, llm if body.use_llm else None)

    if web_dir is not None:
        @app.get("/")
        def index():
            return FileResponse(Path(web_dir) / "index.html")

    return app


def load_llm_accuracy(root: Path, game_key: str) -> dict:
    """참고 비교 화면의 경고에 쓸 LLM 참고 라벨 정확도(14단계 시험셋, docs/error_breakdown_v1.md)."""
    p = root / "data" / "eval" / "error_breakdown_v1.json"
    if not p.exists():
        return {}
    m = json.loads(p.read_text(encoding="utf-8"))["sets"]["시험셋"]["methods"].get("LLM v1")
    if not m:
        return {}
    pt = m["per_type"]
    return {game_key: {"set": "시험셋 200건(직접 라벨)", "macro_f1": m["macro_f1"],
                       "per_type": {t: {"predicted": pt[t]["predicted"], "support": pt[t]["support"], "f1": pt[t]["f1"]}
                                    for t in pt},
                       "source": "docs/error_breakdown_v1.md"}}


def load_summary(root: Path) -> dict | None:
    s = root / "data" / "summary_public" / "summary_v1.json"
    c = root / "data" / "summary_public" / "citation_check_v1.json"
    if not s.exists():
        return None
    d, chk = json.loads(s.read_text(encoding="utf-8")), json.loads(c.read_text(encoding="utf-8"))
    return {"results": d["results"],
            "check": {"checked": chk["checked"], "faithful": chk["faithful"], "rate": chk["rate"],
                      "target": chk["target"], "met": chk["met"], "removed": d["meta"]["sentences_removed"],
                      "generated": d["meta"]["sentences_total"]},
            "note": "13단계 LLM 인용 요약(LLM 라벨 기준으로 근거를 골랐다). 보조 자료로만 본다."}
