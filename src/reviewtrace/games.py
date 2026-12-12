"""화면 서버·배치가 쓰는 게임별 데이터 읽기 (PC 에서만: 원문은 data/clean, 근거 구절은 runs/)."""
from __future__ import annotations

import csv
import json
import uuid
from pathlib import Path

from reviewtrace.batch import day, load_batch_items, load_bundles, read_trace
from reviewtrace.collect import read_jsonl
from reviewtrace.service import Game


def load_items(root: Path, role: str) -> tuple[list[dict], dict]:
    """주 게임은 10단계 배치와 같은 순서·기간. 보조 게임은 묶음이 없어 모두 '묶음 밖'이다."""
    if role == "main":
        return load_batch_items(root)
    m = json.loads((root / "data" / "manifest" / "data_manifest.json").read_text(encoding="utf-8"))
    g = next(x for x in m["games"] if x["role"] == role)
    rows = read_jsonl(root / "data" / "clean" / f"{g['appid']}_negative_clean.jsonl")
    items = [{"review_id": str(r["recommendationid"]), "review": r["review"], "language": r["language"],
              "created": int(r["timestamp_created"]), "day": day(r["timestamp_created"]), "period": "묶음 밖"}
             for r in rows]
    items.sort(key=lambda x: (x["created"], x["review_id"]))
    return items, {"game": g["name"], "appid": g["appid"], "bundles": {}}


def build_games(root: Path, cfg: dict) -> dict[str, Game]:
    games = {}
    for key, gc in cfg["games"].items():
        items, meta = load_items(root, gc["role"])
        g = Game(key=key, name=meta["game"], db_path=root / gc["db"], state_path=root / gc["state"],
                 text={it["review_id"]: it["review"] for it in items}, periods=meta["bundles"])
        if gc["role"] == "main":
            with (root / gc["pred_csv"]).open(encoding="utf-8") as f:
                g.ref = {r["review_id"]: {"llm_labels": r["llm_labels"], "llm_status": r["llm_status"]}
                         for r in csv.DictReader(f)}
            for rid, rec in read_trace(root / "runs" / gc["llm_run"] / "trace.jsonl").items():
                if rid in g.ref:
                    g.ref[rid].update(llm_evidence=rec.get("evidence_span", ""), llm_evidence_ok=rec.get("evidence_ok"))
            agg = json.loads((root / gc["agg_json"]).read_text(encoding="utf-8"))
            g.fallback_success = {"run_id": agg["run_id"], "finished_at": agg["generated_at"],
                                  "rows": agg["pred_rows"], "missing": 0}
        else:
            for rid, r in read_trace(root / "runs" / gc["run"] / "kw_trace.jsonl").items():
                g.ref[rid] = {k: r.get(k) for k in ("llm_labels", "llm_status", "llm_evidence", "llm_evidence_ok")}
        games[key] = g
    return games


def make_llm(root: Path, environment: str = "service", release: str = ""):
    """고정 LLM 설정(config/llm_v1.json)으로 참고 라벨을 붙이는 함수와 연결 확인 함수를 만든다."""
    from reviewtrace.classify import classify_one
    from reviewtrace.ollama_client import OllamaClient
    from reviewtrace.prompts import build_prompt
    from reviewtrace.tracing import Tracer, read_env

    cfg = json.loads((root / "config" / "llm_v1.json").read_text(encoding="utf-8"))
    client = OllamaClient(cfg["model"], options=dict(cfg["options"]), timeout=120)
    prompt = build_prompt(root, cfg["prompt_version"], cfg["guide_version"])
    if prompt["sha256"] != cfg["prompt_sha256"]:
        raise RuntimeError("프롬프트 해시가 고정값과 다르다")
    tracer = Tracer(read_env(root / ".env"), environment=environment, release=release)

    def probe() -> dict:
        try:
            v = client.http.get(client.base_url + "/api/version", timeout=1).json()["version"]
            return {"reachable": True, "ollama": v, "model": cfg["model"], "prompt": cfg["prompt_version"],
                    "langfuse": tracer.enabled}
        except Exception as e:  # noqa: BLE001
            return {"reachable": False, "reason": type(e).__name__, "langfuse": tracer.enabled}

    def classify(text: str, review_id: str | None = None, split: str = "try") -> dict:
        if review_id is None and not probe()["reachable"]:
            # 화면에서 넣어 본 리뷰는 기다리지 않고 바로 알린다(배치는 classify_one 의 재시도 규칙을 따른다)
            return {"labels": [], "status": "failed", "error_code": "provider_unavailable", "evidence_span": "",
                    "evidence_ok": False}
        rec = classify_one(client, prompt, review_id or f"try-{uuid.uuid4().hex[:8]}", text,
                           run_id=release or environment, split=split, threshold=cfg["confidence_threshold"],
                           tracer=tracer if tracer.enabled else None)
        tracer.flush()
        return rec

    return classify, probe, cfg
