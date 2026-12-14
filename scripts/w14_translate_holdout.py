"""14주차: 새 확인셋 영어 리뷰의 참고용 한국어 번역 (로컬 Ollama qwen3:8b).  python scripts/w14_translate_holdout.py

- 라벨링 도구가 원문 아래에 참고로 띄운다. 라벨은 원문 기준으로 정한다(6·7단계와 같음).
- 분류 모델(qwen2.5:7b-instruct)이 아닌 모델로 번역해, 정답에 분류 모델의 해석이 섞이지 않게 한다.
- 원문은 PC 밖으로 나가지 않는다. 결과는 data/clean/translations_ko_eval_v2.jsonl (저장소 제외).
- 이어 하기: 이미 번역한 리뷰는 건너뛴다.
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reviewtrace.collect import read_jsonl  # noqa: E402
from reviewtrace.ollama_client import OllamaClient, parse_json  # noqa: E402

MODEL = "qwen3:8b"
SYSTEM = ("너는 번역기다. 사용자가 주는 영어 게임 리뷰를 한국어로 직역한다. 해석·설명·요약·평가를 덧붙이지 않는다. "
          "반어나 비꼼도 원문 표현 그대로 옮긴다. 게임 용어(boss, runback, pogo, bench 등)는 알아볼 수 있게 옮기거나 그대로 둔다.")
SCHEMA = {"type": "object", "properties": {"ko": {"type": "string"}}, "required": ["ko"]}


def main():
    ids = list(csv.DictReader((ROOT / "data" / "splits" / "eval_v2_ids.csv").open(encoding="utf-8")))
    m = json.loads((ROOT / "data" / "manifest" / "data_manifest.json").read_text(encoding="utf-8"))
    appid = next(g for g in m["games"] if g["role"] == "main")["appid"]
    text = {str(r["recommendationid"]): r["review"] for r in read_jsonl(ROOT / "data" / "clean" / f"{appid}_negative_clean.jsonl")}
    out = ROOT / "data" / "clean" / "translations_ko_eval_v2.jsonl"
    done = {r["review_id"] for r in read_jsonl(out)} if out.exists() else set()
    todo = [x for x in ids if x["language"] == "english" and x["review_id"] not in done]
    client = OllamaClient(MODEL, options={"temperature": 0, "seed": 0, "num_ctx": 8192, "num_predict": 2048}, timeout=300)
    print(f"번역 {len(todo)}건 ({MODEL})")
    with out.open("a", encoding="utf-8", newline="\n") as f:
        for i, x in enumerate(todo, 1):
            r = client.chat([{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": text[x["review_id"]][:6000]}], SCHEMA)
            obj, err = parse_json(r["raw"])
            ko = (obj or {}).get("ko", "") if not err else ""
            f.write(json.dumps({"review_id": x["review_id"], "ko": ko, "model": MODEL}, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}")
    print("완료: data/clean/translations_ko_eval_v2.jsonl")


if __name__ == "__main__":
    main()
