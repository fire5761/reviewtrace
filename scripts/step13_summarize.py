"""13단계: 유형별 인용 요약·검증.  python scripts/step13_summarize.py [--limit-types 1] [--no-langfuse]

- 범위: 묶음 A, 묶음 B, 전체 기간. 각 범위에서 확정 기준 n ≥ 30 인 유형(순위 대상 T01–T09)마다 요약 1개.
- 근거 리뷰: 그 범위·유형의 확정 기준 리뷰를 로컬 임베딩(기준선 B 와 같은 다국어 MiniLM)으로 k-평균 10묶음으로 나눠
  묶음마다 중심에 가장 가까운 리뷰 1건(src/reviewtrace/summarize.py).
- 모델·설정: 9단계 고정 모델(config/llm_v1.json)을 그대로 쓰고, 요약용 출력 길이만 config/summary_v1.json 값으로 늘린다.
- 사람 충실도 검사용 표본: 남은 문장 중 50개(시드 고정) → data/summary/check_sample_v1.json (PC 에만, 원문 구절 포함)
결과(저장소): data/summary_public/summary_v1.json, docs/summary_report.md, logs/step13.log
결과(PC에만): data/summary/summary_v1.json (원문 구절 포함), data/summary/check_sample_v1.json
"""
import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reviewtrace.aggregate import CONFIRMED, aggregate, connect, load_pred  # noqa: E402
from reviewtrace.collect import read_jsonl  # noqa: E402
from reviewtrace.ollama_client import OllamaClient, ProviderError  # noqa: E402
from reviewtrace import summarize as S  # noqa: E402
from reviewtrace.tracing import Tracer, read_env  # noqa: E402

lines = []


def log(m):
    print(m, flush=True)
    lines.append(str(m))
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "step13.log").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(S.dumps(obj), encoding="utf-8", newline="\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-types", type=int, default=0, help="점검용: 범위마다 앞 N개 유형만")
    ap.add_argument("--no-langfuse", action="store_true")
    args = ap.parse_args()
    llm = json.loads((ROOT / "config" / "llm_v1.json").read_text(encoding="utf-8"))
    scfg = json.loads((ROOT / "config" / "summary_v1.json").read_text(encoding="utf-8"))
    agg_cfg = json.loads((ROOT / "config" / "aggregation_v1.json").read_text(encoding="utf-8"))
    types = json.loads((ROOT / "config" / "types.json").read_text(encoding="utf-8"))["types"]
    names = {t["id"]: t["name"] for t in types}
    if scfg["prompt_sha256"] != S.prompt_sha():
        log(f"STOP 요약 프롬프트 해시가 config/summary_v1.json 과 다르다 ({S.prompt_sha()[:12]})")
        return
    started = datetime.now(timezone.utc)
    run_id = "s13-" + started.strftime("%Y%m%dT%H%M%SZ") + ("-smoke" if args.limit_types else "")
    client = OllamaClient(llm["model"], options={**llm["options"], **scfg["options_override"]})
    try:
        info = client.probe()
    except ProviderError as e:
        log(f"STOP Ollama 연결 실패 ({e.code})")
        return
    if info["digest"] != llm["model_digest"]:
        log("STOP 모델 digest 가 9단계 고정값과 다르다")
        return
    tracer = Tracer(read_env(ROOT / ".env"), environment="summary", release=run_id, enabled=not args.no_langfuse)
    log(f"run_id={run_id} · {llm['model']} · {S.VERSION} · Langfuse {'켜짐' if tracer.enabled else '꺼짐 (' + str(tracer.error) + ')'}")

    bdir = sorted(d for d in (ROOT / "data" / "llm").glob("batch_*") if (d / "pred.csv").exists())[-1]
    con = connect(ROOT / "data" / "agg" / "reviewtrace.duckdb")
    load_pred(con, bdir / "pred.csv", bdir.name.replace("batch_", ""))
    bundles = json.loads((ROOT / "data" / "splits" / "split_summary.json").read_text(encoding="utf-8"))["bundles"]
    scopes = [("A", f"묶음 A ({bundles['A']['start']}–{bundles['A']['end']})"),
              ("B", f"묶음 B ({bundles['B']['start']}–{bundles['B']['end']})"), (None, "전체 수집 기간")]
    st = ",".join(f"'{s}'" for s in CONFIRMED)
    jobs = []
    for period, label in scopes:
        res = aggregate(con, agg_cfg["min_sample"], period=period)
        ranked = [t for t, _ in res["confirmed"]["ranked"]]
        if args.limit_types:
            ranked = ranked[:args.limit_types]
        for t in ranked:
            w = "period = ?" if period else "TRUE"
            ids = [r[0] for r in con.execute(
                f"SELECT review_id FROM current WHERE {w} AND status IN ({st}) AND list_contains(string_split(labels, ';'), ?) ORDER BY review_id",
                ([period] if period else []) + [t]).fetchall()]
            jobs.append({"scope": period or "ALL", "scope_label": label, "type": t, "candidates": ids,
                         "rank": ranked.index(t) + 1, "n": res["confirmed"]["counts"][t]})
    need = sorted({i for j in jobs for i in j["candidates"]})
    log(f"요약 {len(jobs)}개 · 후보 리뷰 {len(need):,}건 임베딩")
    m = json.loads((ROOT / "data" / "manifest" / "data_manifest.json").read_text(encoding="utf-8"))
    main_game = next(g for g in m["games"] if g["role"] == "main")
    needset = set(need)
    texts = {str(r["recommendationid"]): r["review"] for r in read_jsonl(ROOT / "data" / "clean" / f"{main_game['appid']}_negative_clean.jsonl")
             if str(r["recommendationid"]) in needset}
    from sentence_transformers import SentenceTransformer
    from reviewtrace.baseline_bertopic import MODEL
    t_emb = time.time()
    emb = SentenceTransformer(MODEL).encode([texts[i][:512] for i in need], batch_size=128, show_progress_bar=False)
    row = {rid: k for k, rid in enumerate(need)}
    log(f"임베딩 {time.time() - t_emb:.0f}초 ({MODEL})")

    results = []
    for j in jobs:
        ev = S.select_evidence(j["candidates"], emb[[row[i] for i in j["candidates"]]], scfg["k_evidence"], scfg["seed"])
        rec = S.summarize(client, f"{j['type']} {names[j['type']]}", j["scope_label"], [(i, texts[i]) for i in ev],
                          tracer=tracer, trace_meta={"run_id": run_id, "scope": j["scope"], "type": j["type"]})
        rec.update({k: j[k] for k in ("scope", "scope_label", "type", "rank", "n")}, candidates=len(j["candidates"]))
        results.append(rec)
        log(f"  {j['scope']:>3} {j['type']} (n={j['n']}) 근거 {len(ev)} · 남김 {len(rec['kept'])} · 지움 {len(rec['removed'])} "
            f"{[r['reason'] for r in rec['removed']]} · {rec['latency_ms']/1000:.1f}s{' ERR=' + rec['error_code'] if rec['error_code'] else ''}")
    tracer.flush()
    finished = datetime.now(timezone.utc)
    kept = [(r, s) for r in results for s in r["kept"]]
    removed = sum(len(r["removed"]) for r in results)
    total = len(kept) + removed
    summary = {"run_id": run_id, "model": info, "prompt_version": S.VERSION, "prompt_sha256": S.prompt_sha(),
               "options": client.options, "k_evidence": scfg["k_evidence"], "seed": scfg["seed"],
               "embedding_model": MODEL, "started_at": started.isoformat(timespec="seconds"),
               "finished_at": finished.isoformat(timespec="seconds"),
               "wall_seconds": round((finished - started).total_seconds(), 1),
               "summaries": len(results), "schema_failed": sum(not r["schema_ok"] for r in results),
               "sentences_total": total, "sentences_kept": len(kept), "sentences_removed": removed,
               "removed_rate": round(removed / total, 4) if total else None,
               "input_tokens": sum(r["input_tokens"] for r in results), "output_tokens": sum(r["output_tokens"] for r in results),
               "latency_ms_sum": round(sum(r["latency_ms"] for r in results), 1),
               "langfuse": {"enabled": tracer.enabled, "error": tracer.error}}
    if args.limit_types:
        dump(ROOT / "runs" / run_id / "summary.json", {"meta": summary, "results": results})
        log(f"점검 실행이라 결과를 고정하지 않는다: runs/{run_id}/summary.json")
        return
    dump(ROOT / "data" / "summary" / "summary_v1.json", {"meta": summary, "results": results})
    dump(ROOT / "data" / "summary_public" / "summary_v1.json", {"meta": summary, "results": [S.public_view(r) for r in results]})
    rnd = random.Random(scfg["seed"])
    sample = rnd.sample(kept, min(scfg["check_sample"], len(kept)))
    dump(ROOT / "data" / "summary" / "check_sample_v1.json", {"run_id": run_id, "items": [
        {"sid": f"{r['scope']}-{r['type']}-{r['kept'].index(s) + 1}", "scope": r["scope_label"], "type": r["type"],
         "text": s["text"], "citations": [{**c, "review": texts[c["review_id"]][:S.MAX_REVIEW_CHARS]} for c in s["citations"]]}
        for r, s in sample]})
    write_report(summary, results, names)
    log(f"완료: 문장 {total} · 남김 {len(kept)} · 지움 {removed} ({summary['removed_rate']:.1%}) · 검사 표본 {len(sample)}")


def write_report(meta, results, names):
    L = ["# 유형별 인용 요약·검증 (13단계)", "",
         f"- 실행 {meta['run_id']} · {meta['model']['model']} (9단계 고정 모델) · 프롬프트 {meta['prompt_version']} (sha256 {meta['prompt_sha256'][:12]})",
         f"- 근거 리뷰: 범위·유형의 확정 기준 리뷰를 {meta['embedding_model'].split('/')[-1]} 임베딩으로 {meta['k_evidence']}묶음(k-평균, 시드 {meta['seed']})으로 나눠 묶음마다 중심에 가장 가까운 1건",
         "- 인용 검증(자동): 인용 없음·없는 리뷰 ID·원문에 없는 구절·8자 미만 구절이면 문장을 지운다. 다시 생성하지 않는다.",
         f"- 걸린 시간 {meta['wall_seconds']/60:.1f}분 · 토큰 입력 {meta['input_tokens']:,} / 출력 {meta['output_tokens']:,} · API 비용 0원(로컬)", "",
         "## 1. 자동 인용 검증", "", "| 지표 | 값 |", "|---|---|",
         f"| 요약 수 | {meta['summaries']} (형식 실패 {meta['schema_failed']}) |",
         f"| 생성 문장 | {meta['sentences_total']} |",
         f"| 지운 문장 (자동 검증 제거율) | {meta['sentences_removed']} ({meta['removed_rate']:.1%}) |",
         f"| 화면에 보일 문장 | {meta['sentences_kept']} |", ""]
    from collections import Counter
    rc = Counter(r["reason"] for x in results for r in x["removed"])
    if rc:
        L += ["지운 사유: " + ", ".join(f"{k} {v}" for k, v in rc.most_common()), ""]
    L += ["사람 충실도 검사(R03 목표: 화면에 보일 문장 50개 중 48개 이상)는 `scripts/citation_check_tool.py`로 따로 하고, 결과는 14단계 평가 리포트에 넣는다.", "",
          "## 2. 범위·유형별 요약", "",
          "원문 구절은 저장소에 올리지 않는다(A8). 문장 끝 괄호는 근거 리뷰 ID다.", ""]
    for r in results:
        L += [f"### {r['scope_label']} · {r['type']} {names[r['type']]} (확정 n={r['n']}, {r['rank']}위)", ""]
        for s in r["kept"]:
            L.append(f"- {s['text']} ({', '.join(c['review_id'] for c in s['citations'])})")
        if r["removed"]:
            L.append(f"- *인용 검증 실패로 지운 문장 {len(r['removed'])}개*")
        if not r["schema_ok"]:
            L.append(f"- *요약 생성 실패({r['error_code']}): 근거 리뷰 목록으로 대체 — {', '.join(r['evidence_ids'])}*")
        L.append("")
    (ROOT / "docs" / "summary_report.md").write_text("\n".join(L), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
