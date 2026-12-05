import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reviewtrace import summarize as S  # noqa: E402
from reviewtrace.ollama_client import ProviderError  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DOCS = [("101", "The runbacks to every boss are painfully long and boring."),
        ("102", "Bosses deal two masks of damage, way too punishing for casual players."),
        ("103", "Exploration gives no reward at all, just rosaries you lose on death.")]


class Fake:
    model = "fake:1"
    options = {"temperature": 0}

    def __init__(self, outs):
        self.outs, self.calls = list(outs), []

    def chat(self, messages, schema):
        self.calls.append((messages, schema))
        o = self.outs.pop(0)
        if isinstance(o, Exception):
            raise o
        return {"raw": o if isinstance(o, str) else json.dumps(o, ensure_ascii=False), "done_reason": "stop",
                "latency_ms": 5.0, "load_ms": 0, "input_tokens": 300, "output_tokens": 80, "options": {}}


def sent(text, *cites):
    return {"text": text, "citations": [{"review_id": r, "quote": q} for r, q in cites]}


def test_prompt_hash_matches_config():
    cfg = json.loads((ROOT / "config" / "summary_v1.json").read_text(encoding="utf-8"))
    assert cfg["prompt_sha256"] == S.prompt_sha() and cfg["prompt_version"] == S.VERSION


def test_verify_rules():
    d = dict(DOCS)
    kept, removed = S.verify([
        sent("재도전 이동이 길다.", ("101", "runbacks to every boss are painfully  LONG")),
        sent("피해가 크다.", ("102", "three masks of damage")),
        sent("근거 없음."),
        sent("없는 리뷰.", ("999", "painfully long and boring")),
        sent("짧은 인용.", ("103", "no")),
        sent("하나라도 틀리면 지움.", ("101", "painfully long"), ("103", "rewards everywhere")),
    ], d)
    assert len(kept) == 1
    assert [r["reason"] for r in removed] == ["quote_not_verbatim", "no_citation", "unknown_review_id",
                                               "quote_too_short", "quote_not_verbatim"]


def test_select_evidence_deterministic_and_diverse():
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(3, 8)) * 5
    emb = np.vstack([c + rng.normal(size=(20, 8)) * 0.1 for c in centers])
    ids = [str(i) for i in range(60)]
    a = S.select_evidence(ids, emb, k=3, seed=1)
    assert a == S.select_evidence(ids, emb, k=3, seed=1)
    assert sorted(int(x) // 20 for x in a) == [0, 1, 2]  # 묶음마다 하나씩
    assert S.select_evidence(ids[:2], emb[:2], k=3) == ids[:2]


def test_summarize_retry_then_verify_without_regeneration():
    good = {"sentences": [sent("재도전 이동이 길고 지루하다는 불만이 있다.", ("101", "painfully long and boring")),
                          sent("일부 리뷰는 보상이 없다고 말한다.", ("103", "rewards everywhere"))]}
    c = Fake(["not json", good])
    rec = S.summarize(c, "T03 밸런스·난이도", "묶음 A", DOCS)
    assert rec["schema_ok"] and len(rec["attempts"]) == 2
    assert len(rec["kept"]) == 1 and rec["removed"][0]["reason"] == "quote_not_verbatim"
    assert len(c.calls) == 2  # 인용 검증 실패로는 다시 묻지 않는다
    assert c.calls[0][1]["properties"]["sentences"]["items"]["properties"]["citations"]["items"]["properties"]["review_id"]["enum"] == ["101", "102", "103"]
    assert "<reviews>" in c.calls[0][0][1]["content"] and "[review_id=101]" in c.calls[0][0][1]["content"]


def test_summarize_schema_fail_and_provider_error():
    rec = S.summarize(Fake(["x", "y", "z"]), "T03", "A", DOCS)
    assert not rec["schema_ok"] and rec["kept"] == [] and rec["error_code"] == "json_syntax"
    rec = S.summarize(Fake([ProviderError("provider_timeout")]), "T03", "A", DOCS)
    assert not rec["schema_ok"] and rec["error_code"] == "provider_timeout"


def test_public_view_strips_quotes():
    rec = S.summarize(Fake([{"sentences": [sent("길다.", ("101", "painfully long and boring"))]}]), "T03", "A", DOCS)
    pub = S.public_view(rec)
    assert pub["kept"] == [{"text": "길다.", "review_ids": ["101"]}]
    assert "painfully" not in json.dumps(pub)
