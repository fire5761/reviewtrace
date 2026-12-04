import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reviewtrace.classify import (check_contract, classify_one, confidence_bins, decide_status,
                                  evidence_ok, summarize)  # noqa: E402
from reviewtrace.ollama_client import ProviderError  # noqa: E402
from reviewtrace.prompts import build_prompt  # noqa: E402
from reviewtrace.tracing import Tracer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NOTES = ["게임외", "할인요청", "현지화", "분류불가"]


def good(**kw):
    d = {"evidence_span": "runbacks are painfully long", "labels": ["T03"], "other_note": "",
         "sarcasm_suspected": False, "confidence": 0.8}
    d.update(kw)
    return d


class FakeClient:
    model = "fake:1"
    options = {"temperature": 0, "seed": 0}
    info = {"digest": "abc"}

    def __init__(self, outputs):
        self.outputs, self.calls = list(outputs), []

    def chat(self, messages, schema):
        self.calls.append(messages)
        o = self.outputs.pop(0)
        if isinstance(o, Exception):
            raise o
        raw = o if isinstance(o, str) else json.dumps(o)
        return {"raw": raw, "done_reason": "stop", "latency_ms": 10.0, "load_ms": 0.0,
                "input_tokens": 100, "output_tokens": 20, "options": {}}


@pytest.fixture(scope="module")
def prompt():
    return build_prompt(ROOT, "cls-v1", "v0.1")


def test_prompts_are_deterministic_and_differ_by_boundary_only():
    p1, p2 = build_prompt(ROOT, "cls-v1", "v0.1"), build_prompt(ROOT, "cls-v2", "v0.1")
    assert p1["sha256"] == build_prompt(ROOT, "cls-v1", "v0.1")["sha256"]
    assert p1["sha256"] != p2["sha256"]
    assert "경계:" not in p1["system"] and "경계:" in p2["system"]
    assert "헷갈리는 사례" in p2["system"] and "T04 가격·과금, T07 콘텐츠 부족" in p2["system"]
    assert all(f"T{i:02d}" in p1["system"] for i in range(1, 11))
    for v, p in (("cls-v1", p1), ("cls-v2", p2)):
        saved = ROOT / "prompts" / f"{v}.txt"
        assert saved.read_text(encoding="utf-8") == p["system"] + "\n"


def test_contract_checks():
    assert check_contract(good(), NOTES)[1] is None
    assert check_contract(good(labels=["T11"]), NOTES)[1].startswith("schema_enum")
    assert check_contract(good(confidence=1.5), NOTES)[1].startswith("schema_range")
    assert check_contract(good(labels=["T10"]), NOTES)[1].startswith("schema_note")
    assert check_contract(good(labels=["T10"], other_note="현지화"), NOTES)[1] is None
    assert check_contract(good(labels=["T03", "T03"]), NOTES)[1].startswith("schema_duplicate")
    assert check_contract(good(evidence_span=""), NOTES)[1].startswith("schema_evidence_empty")
    assert check_contract(good(labels=[], evidence_span=""), NOTES)[1] is None
    d = good()
    del d["confidence"]
    assert check_contract(d, NOTES)[1].startswith("schema_missing_key")


def test_evidence_verbatim_normalizes_space_case_quotes_only():
    text = "Great art but the boss  runbacks are\nPainfully long. It’s bad"
    assert evidence_ok("runbacks are painfully long", text)
    assert evidence_ok("it's bad", text)
    assert not evidence_ok("runbacks are very long", text)


def test_status_rules():
    base = {"schema_ok": True, "confidence": 0.8, "sarcasm_suspected": False, "evidence_ok": True}
    assert decide_status(base, 0.6) == "auto_confirmed"
    assert decide_status({**base, "confidence": 0.5}, 0.6) == "pending_review"
    assert decide_status({**base, "sarcasm_suspected": True}, 0.6) == "pending_review"
    assert decide_status({**base, "evidence_ok": False}, 0.6) == "pending_review"
    assert decide_status({**base, "schema_ok": False}, 0.6) == "failed"


TEXT = "Great art but the boss runbacks are painfully long"


def test_classify_ok_and_trace_fields(prompt):
    c = FakeClient([good()])
    r = classify_one(c, prompt, "1", TEXT, run_id="r", split="dev")
    assert r["status"] == "auto_confirmed" and r["labels"] == ["T03"] and r["evidence_ok"]
    for k in ("trace_id", "prompt_sha256", "model", "input_sha256", "latency_ms", "input_tokens", "started_at"):
        assert r[k]
    assert "review" not in r  # 본문은 trace 에 넣지 않는다
    assert c.calls[0][1]["content"].startswith("<review>")


def test_schema_retry_with_feedback_then_success(prompt):
    c = FakeClient(["not json", good(labels=["T99"]), good()])
    r = classify_one(c, prompt, "1", TEXT, run_id="r", split="dev")
    assert r["schema_ok"] and len(r["attempts"]) == 3
    assert r["attempts"][0]["error_code"].startswith("json_syntax")
    assert "형식에 맞지 않는다" in c.calls[1][-1]["content"]


def test_schema_fails_three_times(prompt):
    c = FakeClient(["x", "y", "z"])
    r = classify_one(c, prompt, "1", TEXT, run_id="r", split="dev")
    assert r["status"] == "failed" and r["error_code"] == "json_syntax" and r["labels"] == []


def test_provider_error_retried_separately(prompt):
    waits = []
    c = FakeClient([ProviderError("provider_timeout"), good()])
    r = classify_one(c, prompt, "1", TEXT, run_id="r", split="dev", sleep=waits.append)
    assert r["schema_ok"] and r["provider_retries"] == 1 and waits == [5]
    c = FakeClient([ProviderError("provider_unavailable")] * 4)
    r = classify_one(c, prompt, "1", TEXT, run_id="r", split="dev", sleep=lambda s: None)
    assert r["status"] == "failed" and r["error_code"] == "provider_unavailable"


def test_unsupported_evidence_goes_to_review(prompt):
    c = FakeClient([good(evidence_span="the map is useless")])
    r = classify_one(c, prompt, "1", TEXT, run_id="r", split="dev")
    assert r["schema_ok"] and not r["evidence_ok"] and r["status"] == "pending_review"


def test_summary_and_bins(prompt):
    gold = {"1": {"T03"}, "2": {"T07"}}
    r1 = classify_one(FakeClient([good(confidence=0.9)]), prompt, "1", TEXT, run_id="r", split="dev")
    r2 = classify_one(FakeClient([good(confidence=0.55)]), prompt, "2", TEXT, run_id="r", split="dev")
    s = summarize([r1, r2], gold, 0.6)
    assert s["review_queue_ratio"] == 0.5 and s["auto_confirmed_error_rate"] == 0.0
    assert s["pending_reasons"] == {"low_confidence": 1, "sarcasm_suspected": 0, "evidence_not_verbatim": 0}
    s = summarize([r1, r2], gold, 0.5)
    assert s["auto_confirmed_error_rate"] == 0.5
    bins = {b["bin"]: b for b in confidence_bins([r1, r2], gold)}
    assert bins["[0.9, 1.0]"]["exact_match"] == 1.0 and bins["[0.5, 0.6)"]["exact_match"] == 0.0


def test_tracer_refuses_non_local_and_missing_env():
    assert Tracer({}).error == "langfuse_env_missing"
    t = Tracer({"LANGFUSE_BASE_URL": "https://cloud.langfuse.com", "LANGFUSE_PUBLIC_KEY": "p",
                "LANGFUSE_SECRET_KEY": "s"})
    assert not t.enabled and t.error == "langfuse_not_localhost"


def test_tracer_fails_open_when_server_down(prompt):
    t = Tracer({"LANGFUSE_BASE_URL": "http://localhost:59999", "LANGFUSE_PUBLIC_KEY": "pk-lf-x",
                "LANGFUSE_SECRET_KEY": "sk-lf-x"})
    assert not t.enabled
    r = classify_one(FakeClient([good()]), prompt, "1", TEXT, run_id="r", split="dev", tracer=t)
    assert r["status"] == "auto_confirmed" and r["langfuse_trace_id"] is None


def test_frozen_prompt_matches_config():
    cfg = json.loads((ROOT / "config" / "llm_v1.json").read_text(encoding="utf-8"))
    p = build_prompt(ROOT, cfg["prompt_version"], cfg["guide_version"])
    assert p["sha256"] == cfg["prompt_sha256"]
