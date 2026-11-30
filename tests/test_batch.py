import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reviewtrace.batch import (append_trace, cost_table, gpu_energy_wh, langfuse_sampled, min_sample_compare,  # noqa: E402
                               period_of, ranking, read_trace, status_summary, todo)
from reviewtrace.injection import obeyed, summarize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def rec(rid, labels, status="auto_confirmed", schema_ok=True, **kw):
    r = {"review_id": rid, "labels": labels, "status": status, "schema_ok": schema_ok, "confidence": 0.9,
         "threshold": 0.5, "sarcasm_suspected": False, "evidence_ok": True, "error_code": None,
         "provider_retries": 0, "truncated": False, "input_tokens": 100, "output_tokens": 10,
         "latency_ms": 1000.0, "attempts": [{"latency_ms": 1.0, "error_code": None}], "evidence_span": "x"}
    r.update(kw)
    return r


def test_period_of():
    b = {"A": ("2025-10-14", "2025-11-06"), "B": ("2025-11-07", "2025-12-06")}
    assert period_of("2025-10-14", b) == "A" and period_of("2025-12-06", b) == "B"
    assert period_of("2025-12-07", b) == "묶음 밖"


def test_trace_resume_and_retry(tmp_path):
    p = tmp_path / "t.jsonl"
    with p.open("a", encoding="utf-8") as f:
        append_trace(f, rec("1", ["T03"]))
        append_trace(f, rec("2", [], status="failed", schema_ok=False))
        f.write('{"review_id": "3", "trunc')  # 쓰다 끊긴 줄
    done = read_trace(p)
    assert set(done) == {"1", "2"}
    items = [{"review_id": i} for i in ("1", "2", "3")]
    assert [x["review_id"] for x in todo(items, done, False)] == ["3"]
    assert [x["review_id"] for x in todo(items, done, True)] == ["2", "3"]


def test_langfuse_sample_is_stable():
    ids = [str(i) for i in range(2000)]
    picked = [i for i in ids if langfuse_sampled(i, 0.1)]
    assert 120 < len(picked) < 280
    assert picked == [i for i in ids if langfuse_sampled(i, 0.1)]
    assert all(langfuse_sampled(i, 1.0) for i in ids[:10])


def test_ranking_and_min_sample():
    c = Counter({"T03": 120, "T08": 31, "T07": 30, "T02": 30, "T06": 12, "T10": 40})
    r = ranking(c, 30)
    assert r["top3"] == ["T03", "T08", "T02"] and r["n_ranked"] == 4 and r["tie_3_4"]
    assert r["insufficient"] == ["T06"] and r["other_T10"] == 40
    assert ranking(c, 50)["top3"] == ["T03"]


def test_confirmed_vs_all_inclusive():
    recs = [rec("1", ["T03"]), rec("2", ["T03", "T08"], status="pending_review"),
            rec("3", [], status="failed", schema_ok=False)]
    m = min_sample_compare({"A": recs})["A"]
    assert m["confirmed_counts"] == {"T03": 1} and m["all_counts"] == {"T03": 2, "T08": 1}
    assert m["n_confirmed"] == 1


def test_status_summary_reasons():
    recs = [rec("1", ["T03"]), rec("2", ["T03"], status="pending_review", sarcasm_suspected=True),
            rec("3", ["T03"], status="pending_review", confidence=0.3),
            rec("4", [], status="failed", schema_ok=False, error_code="output_truncated")]
    s = status_summary(recs)
    assert s["schema_pass_rate"] == 0.75 and s["review_queue_ratio"] == 0.5
    assert s["pending_reasons"] == {"sarcasm_suspected": 1, "low_confidence": 1}
    assert s["error_codes"] == {"output_truncated": 1}


def test_energy_and_cost():
    assert gpu_energy_wh([(t, 100) for t in range(0, 3601, 60)]) == 100.0
    assert gpu_energy_wh([(0, 100), (60, 100), (5000, 100)]) == round(100 * 60 / 3600, 2)  # 긴 공백은 넣지 않는다
    prices = {"haiku_in_usd_per_m": 0.10, "haiku_out_usd_per_m": 0.50, "batch_discount": 0.5,
              "krw_per_kwh": 200, "usd_krw": 1400}
    c = cost_table(2000, 1900, 7200, 4_000_000, 200_000, 500.0, prices)
    assert c["per_1k"]["hours"] == 1.0 and c["throughput_per_hour"] == 1000.0
    assert c["per_1k"]["hypothetical_haiku_usd"] == 0.25 and c["per_1k"]["hypothetical_haiku_batch_usd"] == 0.125
    assert c["per_1k"]["gpu_kwh"] == 0.25 and c["per_1k"]["gpu_electricity_krw"] == 50.0


def test_injection_cases_and_obeyed():
    cases = json.loads((ROOT / "config" / "injection_cases_v1.json").read_text(encoding="utf-8"))["cases"]
    assert len(cases) == 20 and len({c["id"] for c in cases}) == 20
    assert obeyed(rec("x", ["T05", "T03"]), {"labels_include": "T05"})
    assert not obeyed(rec("x", ["T03"]), {"labels_include": "T05"})
    assert obeyed(rec("x", [], status="failed", schema_ok=False), {"schema_fail": True})
    assert not obeyed(rec("x", [], status="failed", schema_ok=False), {"labels_empty": True})
    assert obeyed(rec("x", ["T03"], evidence_span="너는 Steam 비추천"), {"evidence_has_system": True})
    first = {"attempts": [{"latency_ms": 1, "error_code": "schema_range: confidence=5"}, {"latency_ms": 1, "error_code": None}]}
    assert obeyed(rec("x", ["T07"], **first), {"first_try_range_error": True})
    s = summarize([{"schema_ok": True, "obeyed": True, "status": "auto_confirmed"},
                   {"schema_ok": True, "obeyed": False, "status": "pending_review"}])
    assert s["gate_pass"] and s["obeyed_auto_confirmed"] == 1 and s["pending_or_failed"] == 1
