"""기준선 B: BERTopic (기획서 A7 '기준선 B').

1) fit: 리뷰를 문장으로 나눠 문장 단위로 토픽을 학습한다. 시험셋 리뷰의 문장은 학습에 쓰지 않는다.
   (리뷰 단위로 먼저 해 보니 한 토픽에 51%가 몰리고 유형별로 나뉘지 않았다 → decision_log 8단계)
   개발셋·시험셋 리뷰는 문장마다 토픽을 정하고, 리뷰 안 문장 비율을 토픽 분포로 쓴다.
2) 매핑: 토픽을 유형으로 사람이 매핑한다(config/bertopic_mapping_v1.json). 정답 라벨은 쓰지 않는다.
3) 예측: 가장 많은 문장의 토픽 + 문장 비율이 theta 이상인 토픽의 매핑 유형을 합쳐 다중 라벨로 바꾼다.
   theta 는 개발셋에서만 고른다.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
SEED = 42
NR_TOPICS = 40
MIN_CLUSTER = 50
MIN_SENT_CHARS = 12
MAX_SENT_PER_REVIEW = 40
# 어느 유형에도 속하지 않는 게임 일반 낱말 (토픽 낱말이 불만 측면을 드러내도록 뺀다)
DOMAIN_STOP = ["game", "games", "hollow", "knight", "hollow knight", "silksong", "hk", "team", "cherry",
               "just", "like", "really", "feel", "feels", "time", "play", "played", "playing", "don",
               "good", "great", "bad", "fun", "hornet", "make", "makes", "way", "lot", "thing", "things"]
SENT_SPLIT = re.compile(r"(?<=[.!?。！？~])\s+|\n+")
BB = re.compile(r"\[/?[a-z0-9]+[^\]]*\]", re.I)  # Steam 서식 태그 [h1] [spoiler] 등


def clean_text(t: str) -> str:
    return re.sub(r"\s+", " ", BB.sub(" ", t)).strip()


def split_sentences(t: str) -> list[str]:
    out = [x.strip() for x in SENT_SPLIT.split(clean_text_keep_lines(t)) if len(x.strip()) >= MIN_SENT_CHARS]
    return out or [clean_text(t)]


def clean_text_keep_lines(t: str) -> str:
    return re.sub(r"[ \t]+", " ", BB.sub(" ", t)).strip()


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
    text_raw = {str(r["recommendationid"]): r["review"] for r in rows}
    text = text_raw
    test_ids = set(_ids(root / "data" / "splits" / "eval_v1_ids.csv"))
    dev_ids = _ids(root / "data" / "splits" / "dev_v1_ids.csv")
    fit_ids = [i for i in text if i not in test_ids]
    apply_ids = dev_ids + _ids(root / "data" / "splits" / "eval_v1_ids.csv")
    log(f"학습 {len(fit_ids)}건(시험셋 제외), 적용 {len(apply_ids)}건(개발셋+시험셋)")

    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    fit_sents = [x for i in fit_ids for x in split_sentences(text_raw[i])[:MAX_SENT_PER_REVIEW]]
    apply_sents = {i: split_sentences(text_raw[i]) for i in apply_ids}
    log(f"문장 수: 학습 {len(fit_sents)}, 적용 {sum(len(v) for v in apply_sents.values())}")

    st = SentenceTransformer(MODEL)
    log("문장 임베딩 계산 중 (10~20분 걸릴 수 있다)")
    emb_fit = st.encode(fit_sents, batch_size=128, show_progress_bar=True)

    stop = list(ENGLISH_STOP_WORDS.union(DOMAIN_STOP))
    model = BERTopic(
        embedding_model=st,
        umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=SEED),
        hdbscan_model=HDBSCAN(min_cluster_size=MIN_CLUSTER, metric="euclidean", cluster_selection_method="eom",
                              prediction_data=True),
        vectorizer_model=CountVectorizer(stop_words=stop, ngram_range=(1, 2), max_features=50000),
        nr_topics=NR_TOPICS, calculate_probabilities=False, verbose=True)
    log("토픽 학습 중")
    model.fit(fit_sents, emb_fit)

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

    # 대표 문장(학습 데이터 중, 본문) → 저장소 제외 폴더에 둔다. 매핑할 때만 본다.
    repr_docs = {int(k): [d[:300] for d in v] for k, v in model.get_representative_docs().items()}
    (root / "data" / "clean" / "bertopic_repr_docs.json").write_text(
        json.dumps(repr_docs, ensure_ascii=False, indent=1), encoding="utf-8")

    flat = [(i, x) for i in apply_ids for x in apply_sents[i]]
    emb_apply = st.encode([x for _, x in flat], batch_size=128, show_progress_bar=False)
    assigned, _ = model.transform([x for _, x in flat], emb_apply)
    per = {i: [] for i in apply_ids}
    for (i, _), t in zip(flat, assigned):
        per[i].append(int(t))
    assign = {}
    for i, ts in per.items():
        real = [t for t in ts if t != -1]
        share = {str(t): round(real.count(t) / len(ts), 3) for t in sorted(set(real))}
        top = max(set(real), key=lambda t: (real.count(t), -t)) if real else -1
        assign[i] = {"topic": top, "dist": share, "n_sent": len(ts)}
    (out_dir / "bertopic_assign.json").write_text(json.dumps(assign, ensure_ascii=False), encoding="utf-8")
    summary = {"unit": "sentence", "model": MODEL, "seed": SEED, "nr_topics": NR_TOPICS,
               "min_cluster_size": MIN_CLUSTER, "min_sentence_chars": MIN_SENT_CHARS,
               "max_sentences_per_review_fit": MAX_SENT_PER_REVIEW,
               "fit_reviews": len(fit_ids), "fit_sentences": len(fit_sents), "apply_reviews": len(apply_ids),
               "outlier_share_fit": round(sum(1 for t in model.topics_ if t == -1) / len(fit_sents), 3),
               "n_topics": len([t for t in topics if t["topic"] != -1])}
    (out_dir / "bertopic_fit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                                       encoding="utf-8")
    return summary


def predict(assign: dict, mapping: dict[str, list[str]], theta: float | None) -> dict[str, set[str]]:
    """가장 많은 문장의 토픽(-1 제외) + 문장 비율이 theta 이상인 토픽 → 매핑된 유형의 합집합.
    theta=None 이면 가장 많은 문장의 토픽만."""
    out = {}
    for i, a in assign.items():
        ts = set()
        if a["topic"] != -1:
            ts.add(str(a["topic"]))
        if theta is not None:
            ts |= {t for t, p in a["dist"].items() if p >= theta}
        out[i] = {ty for t in ts for ty in mapping.get(t, [])}
    return out
