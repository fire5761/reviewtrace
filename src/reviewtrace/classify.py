"""LLM 분류 한 건 (9·10단계). 기획서 A4 출력 계약.

검사는 두 층으로 나눈다 (2·3주차).
- 형식 검사(contract): JSON 문법, 필수 키, 값의 형·범위, 유형 ID, T10↔other_note.
  실패하면 무엇이 틀렸는지 알려 주고 2번까지 다시 묻는다. 그래도 틀리면 status=failed.
- 내용 검사(grounding): evidence_span 이 원문에 글자 그대로 있는가.
  형식은 맞으니 라벨은 남기되, 근거가 원문에 없으면 사람 검토(pending_review)로 보낸다.
- 공급자 오류(연결 끊김·시간 초과·5xx)는 형식 실패와 다른 코드로 남기고 기다렸다가 다시 부른다 (13주차).

status (A4): auto_confirmed = 형식·근거 통과, confidence ≥ 기준, 반어 의심 아님
             pending_review = confidence < 기준, 반어 의심, 또는 근거가 원문에 없음
             failed         = 형식 실패가 3번 이어짐, 또는 공급자 오류가 계속됨
confidence 는 모델이 스스로 적은 값이다. 정확도로 믿지 않고, 개발셋에서 구간별 실제 정답률을 따로 확인한다.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import unicodedata
import uuid
from datetime import datetime, timezone

from .ollama_client import ProviderError, parse_json
from .prompts import MAX_EVIDENCE, TYPE_IDS, user_message

MAX_INPUT_CHARS = 6000  # 이보다 긴 리뷰는 앞부분만 넣고 truncated=true 로 표시한다
SCHEMA_RETRIES = 2
PROVIDER_RETRIES = 3


def sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def check_contract(obj, notes: list[str]) -> tuple[dict | None, str | None]:
    """형식 검사. (정리된 출력, None) 또는 (None, 오류 코드: 설명)."""
    if not isinstance(obj, dict):
        return None, "schema_type: 최상위가 객체가 아님"
    need = ["evidence_span", "labels", "other_note", "sarcasm_suspected", "confidence"]
    miss = [k for k in need if k not in obj]
    if miss:
        return None, f"schema_missing_key: {', '.join(miss)}"
    labels, conf = obj["labels"], obj["confidence"]
    if not isinstance(labels, list) or not all(isinstance(x, str) for x in labels):
        return None, "schema_type: labels 는 문자열 배열"
    bad = [x for x in labels if x not in TYPE_IDS]
    if bad:
        return None, f"schema_enum: 알 수 없는 유형 {bad}"
    if len(set(labels)) != len(labels):
        return None, "schema_duplicate: labels 에 같은 유형이 두 번"
    if isinstance(conf, bool) or not isinstance(conf, (int, float)):
        return None, "schema_type: confidence 는 숫자"
    if not 0 <= conf <= 1:
        return None, f"schema_range: confidence={conf} (0~1)"
    if not isinstance(obj["sarcasm_suspected"], bool):
        return None, "schema_type: sarcasm_suspected 는 true/false"
    if not isinstance(obj["evidence_span"], str) or not isinstance(obj["other_note"], str):
        return None, "schema_type: evidence_span·other_note 는 문자열"
    note = obj["other_note"]
    if "T10" in labels and note not in notes:
        return None, f"schema_note: T10 을 골랐으면 other_note 는 {notes} 중 하나"
    if "T10" not in labels and note:
        return None, "schema_note: T10 이 없으면 other_note 는 빈 문자열"
    if labels and not obj["evidence_span"].strip():
        return None, "schema_evidence_empty: 유형을 골랐으면 evidence_span 을 채운다"
    return {"labels": sorted(labels), "other_note": note, "confidence": float(conf),
            "sarcasm_suspected": obj["sarcasm_suspected"],
            "evidence_span": obj["evidence_span"].strip()}, None


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip().casefold()


def evidence_ok(span: str, text: str) -> bool:
    """근거 구절이 원문에 있는가. 공백·따옴표 모양·대소문자만 맞춰 비교한다 (말 바꿈은 불인정)."""
    if not span:
        return True
    return len(span) <= MAX_EVIDENCE * 2 and _norm(span) in _norm(text)


def decide_status(rec: dict, threshold: float) -> str:
    if not rec["schema_ok"]:
        return "failed"
    if rec["confidence"] < threshold or rec["sarcasm_suspected"] or not rec["evidence_ok"]:
        return "pending_review"
    return "auto_confirmed"


def classify_one(client, prompt: dict, review_id: str, text: str, *, run_id: str, split: str,
                 threshold: float = 0.6, tracer=None, gold: set | None = None,
                 sleep=time.sleep) -> dict:
    """리뷰 한 건을 분류하고 trace 기록(dict)을 돌려준다. 본문은 기록에 넣지 않는다."""
    truncated = len(text) > MAX_INPUT_CHARS
    sent = text[:MAX_INPUT_CHARS]
    rec = {"trace_id": uuid.uuid4().hex, "run_id": run_id, "review_id": review_id, "split": split,
           "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "prompt_version": prompt["version"], "prompt_sha256": prompt["sha256"],
           "guide_version": prompt["guide_version"], "model": client.model,
           "model_digest": (client.info or {}).get("digest"), "options": dict(client.options),
           "input_sha256": sha256(text), "input_chars": len(text), "truncated": truncated,
           "attempts": [], "provider_retries": 0, "schema_ok": False, "error_code": None,
           "labels": [], "other_note": "", "confidence": 0.0, "sarcasm_suspected": False,
           "evidence_span": "", "evidence_ok": False, "status": "failed", "threshold": threshold,
           "latency_ms": 0.0, "input_tokens": 0, "output_tokens": 0, "langfuse_trace_id": None}
    messages = [{"role": "system", "content": prompt["system"]},
                {"role": "user", "content": user_message(sent)}]
    tracer = tracer or _NullTracer()
    t0 = time.perf_counter()
    with tracer.observe(name="classify_review", as_type="span",
                        input={"review_id": review_id, "review": sent},
                        metadata={"split": split, "prompt_version": prompt["version"],
                                  "prompt_sha256": prompt["sha256"][:12], "truncated": truncated},
                        propagate={"session_id": run_id, "trace_name": "classify_review",
                                   "tags": [split, prompt["version"], client.model]}) as root:
        rec["langfuse_trace_id"] = getattr(root, "trace_id", None)
        out = None
        for n in range(1, SCHEMA_RETRIES + 2):
            resp, err = _call(client, messages, prompt, rec, tracer, n, sleep)
            if resp is None:  # 공급자 오류가 계속됨
                rec["error_code"] = err
                break
            obj, err = parse_json(resp["raw"])
            if obj is not None:
                out, err = check_contract(obj, prompt["notes"])
            if resp.get("done_reason") == "length" and out is None:
                err = f"output_truncated: {err}"
            rec["attempts"][-1]["error_code"] = err
            if out is not None:
                break
            rec["error_code"] = err.split(":")[0]
            messages = messages + [
                {"role": "assistant", "content": resp["raw"][:2000]},
                {"role": "user", "content": f"출력이 형식에 맞지 않는다 ({err}). 같은 리뷰를 형식에 맞는 JSON 하나로 다시 답한다."}]
        if out is not None:
            rec.update(out, schema_ok=True, error_code=None)
            rec["evidence_ok"] = evidence_ok(out["evidence_span"], text)
        rec["status"] = decide_status(rec, threshold)
        rec["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        with tracer.observe(name="contract_and_grounding_check", as_type="evaluator",
                            input={"attempts": len(rec["attempts"])},
                            output={"schema_ok": rec["schema_ok"], "evidence_ok": rec["evidence_ok"],
                                    "status": rec["status"], "error_code": rec["error_code"]}):
            pass
        tracer.update(root, output={k: rec[k] for k in ("labels", "other_note", "confidence",
                                                        "sarcasm_suspected", "evidence_span", "status")})
        tid = rec["langfuse_trace_id"]
        tracer.score(tid, "schema_ok", 1 if rec["schema_ok"] else 0, "BOOLEAN", rec["error_code"])
        if rec["schema_ok"]:
            tracer.score(tid, "evidence_verbatim", 1 if rec["evidence_ok"] else 0, "BOOLEAN")
            tracer.score(tid, "confidence", rec["confidence"], "NUMERIC")
        tracer.score(tid, "status", rec["status"], "CATEGORICAL")
        if gold is not None and rec["schema_ok"]:
            pred = set(rec["labels"])
            union = gold | pred
            tracer.score(tid, "label_exact_match", 1 if pred == gold else 0, "BOOLEAN",
                         f"gold={sorted(gold)} pred={sorted(pred)}")
            tracer.score(tid, "label_jaccard", round(len(gold & pred) / len(union), 4) if union else 1.0,
                         "NUMERIC")
    return rec


def _call(client, messages, prompt, rec, tracer, n, sleep):
    """한 번의 모델 호출. 공급자 오류는 기다렸다가 PROVIDER_RETRIES 번까지 다시 부른다."""
    for p in range(PROVIDER_RETRIES + 1):
        with tracer.observe(name=f"ollama_attempt_{n}", as_type="generation", model=client.model,
                            input=messages[1:], model_parameters=client.options,
                            metadata={"prompt_version": prompt["version"], "provider_try": p}) as gen:
            try:
                resp = client.chat(messages, prompt["schema"])
            except ProviderError as e:
                rec["attempts"].append({"n": n, "provider_try": p, "error_code": e.code,
                                        "latency_ms": None, "input_tokens": 0, "output_tokens": 0})
                tracer.update(gen, level="ERROR", status_message=e.code)
                if p == PROVIDER_RETRIES:
                    return None, e.code
                rec["provider_retries"] += 1
                sleep(min(60, 5 * 2 ** p))
                continue
            rec["attempts"].append({"n": n, "provider_try": p, "error_code": None,
                                    "latency_ms": resp["latency_ms"], "load_ms": resp["load_ms"],
                                    "input_tokens": resp["input_tokens"] or 0,
                                    "output_tokens": resp["output_tokens"] or 0,
                                    "done_reason": resp["done_reason"]})
            rec["input_tokens"] += resp["input_tokens"] or 0
            rec["output_tokens"] += resp["output_tokens"] or 0
            tracer.update(gen, output=resp["raw"],
                          usage_details={"input": resp["input_tokens"] or 0,
                                         "output": resp["output_tokens"] or 0},
                          metadata={"latency_ms": resp["latency_ms"], "done_reason": resp["done_reason"]})
            return resp, None
    return None, "provider_unknown"


class _NullTracer:
    enabled = False

    def observe(self, **kw):
        from contextlib import nullcontext
        return nullcontext(None)

    def update(self, *a, **k):
        pass

    def score(self, *a, **k):
        pass


def summarize(recs: list[dict], gold: dict | None, threshold: float) -> dict:
    """한 실행의 형식·근거·지연·토큰·검토 대기 비율. gold 가 있으면 자동 확정 오류율도 낸다."""
    n = len(recs)
    ok = [r for r in recs if r["schema_ok"]]
    status = {}
    for r in recs:
        s = decide_status(r, threshold)
        status[s] = status.get(s, 0) + 1
    auto = [r for r in recs if decide_status(r, threshold) == "auto_confirmed"]
    lat = sorted(r["latency_ms"] for r in recs)
    out = {"n": n, "threshold": threshold,
           "schema_pass_rate": round(len(ok) / n, 4) if n else 0.0,
           "first_try_schema_pass_rate": round(sum(1 for r in recs if r["schema_ok"] and model_calls(r) == 1) / n, 4) if n else 0.0,
           "evidence_verbatim_rate": round(sum(1 for r in ok if r["evidence_ok"]) / len(ok), 4) if ok else 0.0,
           "status_counts": status,
           "review_queue_ratio": round(status.get("pending_review", 0) / n, 4) if n else 0.0,
           "failed": status.get("failed", 0),
           "pending_reasons": pending_reasons(recs, threshold),
           "error_codes": _count(r["error_code"] for r in recs if r["error_code"]),
           "provider_retries": sum(r["provider_retries"] for r in recs),
           "truncated": sum(1 for r in recs if r["truncated"]),
           "latency_ms_p50": lat[n // 2] if n else None,
           "latency_ms_p95": lat[min(n - 1, int(n * 0.95))] if n else None,
           "latency_ms_total": round(sum(lat), 1),
           "input_tokens": sum(r["input_tokens"] for r in recs),
           "output_tokens": sum(r["output_tokens"] for r in recs)}
    if gold is not None:
        wrong = [r for r in auto if set(r["labels"]) != gold[r["review_id"]]]
        out["auto_confirmed_n"] = len(auto)
        out["auto_confirmed_error_rate"] = round(len(wrong) / len(auto), 4) if auto else None
    return out


def pending_reasons(recs: list[dict], threshold: float) -> dict:
    """검토 대기 사유별 건수 (한 건에 사유가 여럿이면 각각 센다)."""
    out = {"low_confidence": 0, "sarcasm_suspected": 0, "evidence_not_verbatim": 0}
    for r in recs:
        if not r["schema_ok"]:
            continue
        out["low_confidence"] += r["confidence"] < threshold
        out["sarcasm_suspected"] += bool(r["sarcasm_suspected"])
        out["evidence_not_verbatim"] += not r["evidence_ok"]
    return out


def model_calls(rec: dict) -> int:
    """공급자 오류를 뺀 실제 모델 응답 수 (1이면 첫 응답에 형식 통과)."""
    return sum(1 for a in rec["attempts"] if a.get("latency_ms") is not None)


def _count(it) -> dict:
    d = {}
    for x in it:
        d[x] = d.get(x, 0) + 1
    return dict(sorted(d.items()))


def confidence_bins(recs: list[dict], gold: dict, edges=(0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001)) -> list[dict]:
    """자기 보고 confidence 구간별 실제 완전 일치율 (2주차: 자기 확신을 정확도로 쓰지 않는다)."""
    rows = []
    ok = [r for r in recs if r["schema_ok"]]
    for lo, hi in zip(edges, edges[1:]):
        b = [r for r in ok if lo <= r["confidence"] < hi]
        hit = sum(1 for r in b if set(r["labels"]) == gold[r["review_id"]])
        rows.append({"bin": f"[{lo:.1f}, {min(hi, 1.0):.1f}{']' if hi > 1 else ')'}", "n": len(b),
                     "exact_match": round(hit / len(b), 4) if b else None})
    return rows


def write_jsonl(path, recs) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
