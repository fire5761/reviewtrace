"""기준선 B: BERTopic (기획서 A7 '기준선 B').

1) fit: 시험셋을 뺀 주 게임 정제본으로 토픽을 학습한다(시험셋 본문은 학습에 쓰지 않는다).
   개발셋·시험셋 리뷰에는 학습된 모델로 토픽과 토픽 분포만 계산해 둔다.
2) 매핑: 토픽을 유형으로 사람이 매핑한다(config/bertopic_mapping_v1.json). 정답 라벨은 쓰지 않는다.
3) 예측: 배정 토픽 + 분포가 theta 이상인 토픽의 매핑 유형을 합쳐 다중 라벨로 바꾼다.
   theta 는 개발셋에서만 고른다.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
SEED = 42
NR_TOPICS = 25
BB = re.compile(r"\[/?[a-z0-9]+[^\]]*\]", re.I)  # Steam 서식 태그 [h1] [spoiler] 등


def clean_text(t: str) -> str:
    return re.sub(r"\s+", " ", BB.sub(" ", t)).strip()


def _ids(path: Path) -> list[str]:
    with path.open(encoding="utf-8") as f:
        return [r["review_id"] for r in csv.DictReader(f)]


def fit_and_export(root: Path, log=print) -> dict:
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from sentence_transformers import SentenceTransformer
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP

    from .collect import read_jsonl

    m = json.loads((root / "data" / "manifest" / "data_manifest.json").read_text(encoding="utf-8"))
    appid = next(g for g in m["games"] if g["role"] == "main")["appid"]
    rows = read_jsonl(root / "data" / "clean" / f"{appid}_negative_clean.jsonl")
    text = {str(r["recommendationid"]): clean_text(r["review"]) for r in rows}
    test_ids = set(_ids(root / "data" / "splits" / "eval_v1_ids.csv"))
    dev_ids = _ids(root / "data" / "splits" / "dev_v1_ids.csv")
    fit_ids = [i for i in text if i not in test_ids]
    apply_ids = dev_ids + _ids(root / "data" / "splits" / "eval_v1_ids.csv")
    log(f"학습 {len(fit_ids)}건(시험셋 제외), 적용 {len(apply_ids)}건(개발셋+시험셋)")

    st = SentenceTransformer(MODEL)
    log("임베딩 계산 중 (몇 분 걸린다)")
    emb_fit = st.encode([text[i] for i in fit_ids], batch_size=64, show_progress_bar=True)
    emb_apply = st.encode([text[i] for i in apply_ids], batch_size=64, show_progress_bar=False)

    model = BERTopic(
        embedding_model=st,
        umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=SEED),
        hdbscan_model=HDBSCAN(min_cluster_size=40, metric="euclidean", cluster_selection_method="eom",
                              prediction_data=True),
        vectorizer_model=CountVectorizer(stop_words="english", ngram_range=(1, 2), max_features=50000),
        nr_topics=NR_TOPICS, calculate_probabilities=False, verbose=True)
    log("토픽 학습 중")
    model.fit([text[i] for i in fit_ids], emb_fit)

    info = model.get_topic_info()
    out_dir = root / "data" / "baseline"
    out_dir.mkdir(parents=True, exist_ok=True)
    topics = []
    for _, r in info.iterrows():
        t = int(r["Topic"])
        words = [w for w, _ in (model.get_topic(t) or [])][:10]
        topics.append({"topic": t, "count": int(r["Count"]), "top_words": " | ".join(words)})
    with (out_dir / "bertopic_topics.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["topic", "count", "top_words"])
        w.writeheader()
        w.writerows(topics)

    # 대표 리뷰(학습 데이터 중, 본문) → 저장소 제외 폴더에 둔다. 매핑할 때만 본다.
    repr_docs = {int(k): [d[:400] for d in v] for k, v in model.get_representative_docs().items()}
    (root / "data" / "clean" / "bertopic_repr_docs.json").write_text(
        json.dumps(repr_docs, ensure_ascii=False, indent=1), encoding="utf-8")

    docs_apply = [text[i] for i in apply_ids]
    assigned, _ = model.transform(docs_apply, emb_apply)
    dist, _ = model.approximate_distribution(docs_apply)
    tids = sorted(t["topic"] for t in topics if t["topic"] != -1)
    assign = {}
    for k, i in enumerate(apply_ids):
        d = {str(tids[j]): round(float(p), 3) for j, p in enumerate(dist[k]) if p >= 0.01}
        assign[i] = {"topic": int(assigned[k]), "dist": d}
    (out_dir / "bertopic_assign.json").write_text(json.dumps(assign, ensure_ascii=False), encoding="utf-8")
    summary = {"model": MODEL, "seed": SEED, "nr_topics": NR_TOPICS, "min_cluster_size": 40,
               "fit_docs": len(fit_ids), "apply_docs": len(apply_ids),
               "outlier_share_fit": round(sum(1 for t in model.topics_ if t == -1) / len(fit_ids), 3),
               "n_topics": len(tids)}
    (out_dir / "bertopic_fit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                                       encoding="utf-8")
    return summary


def predict(assign: dict, mapping: dict[str, list[str]], theta: float | None) -> dict[str, set[str]]:
    """배정 토픽(-1 제외) + 분포가 theta 이상인 토픽 → 매핑된 유형의 합집합. theta=None 이면 배정 토픽만."""
    out = {}
    for i, a in assign.items():
        ts = set()
        if a["topic"] != -1:
            ts.add(str(a["topic"]))
        if theta is not None:
            ts |= {t for t, p in a["dist"].items() if p >= theta}
        out[i] = {ty for t in ts for ty in mapping.get(t, [])}
    return out
