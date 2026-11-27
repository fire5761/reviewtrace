import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reviewtrace.baseline_keywords import KeywordClassifier  # noqa: E402
from reviewtrace.evaluate import bootstrap_diff, evaluate, judgeable  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_macro_excludes_t10_and_low_support():
    ids = [str(i) for i in range(10)]
    gold = {i: {"T03"} for i in ids}
    gold["0"] = {"T03", "T01"}       # T01 지지도 1 → 판정 불가
    gold["1"] = {"T10"}
    pred = {i: {"T03"} for i in ids}
    r = evaluate(gold, pred, ids)
    assert r["judgeable_types"] == ["T03"] and "T01" in r["not_judgeable"]
    # T03: 정답 9, 예측 10, tp 9 → p 0.9 r 1.0 f1 0.9474
    assert r["macro_f1"] == 0.9474 and r["per_type"]["T10"]["support"] == 1


def test_bootstrap_identical_is_zero():
    ids = [str(i) for i in range(30)]
    gold = {i: ({"T03"} if int(i) % 2 else {"T07"}) for i in ids}
    jt = judgeable(gold, ids)
    b = bootstrap_diff(gold, gold, gold, ids, jt, n=200)
    assert b["diff"] == 0 and b["ci95"] == [0, 0]


def test_keyword_classifier_basic():
    kc = KeywordClassifier(ROOT / "config" / "keywords_v1.json")
    assert {"T03", "T09"} <= kc.predict("The music is great but the runback is way too long and unfair")
    assert "T02" in kc.predict("게임이 자꾸 튕겨서 진행이 안 됨")
    assert "T03" not in kc.predict("I hardly played it")       # \bhard\b 는 hardly 에 안 맞는다


def test_bertopic_predict_rule():
    from reviewtrace.baseline_bertopic import clean_text, predict
    assign = {"a": {"topic": 3, "dist": {"3": 0.6, "5": 0.3}}, "b": {"topic": -1, "dist": {"5": 0.2}}}
    mapping = {"3": ["T03"], "5": ["T08"]}
    assert predict(assign, mapping, None) == {"a": {"T03"}, "b": set()}
    assert predict(assign, mapping, 0.25) == {"a": {"T03", "T08"}, "b": set()}
    assert clean_text("[h1]Title[/h1] text [spoiler]x[/spoiler]") == "Title text x"


def test_split_sentences():
    from reviewtrace.baseline_bertopic import split_sentences
    s = split_sentences("[h1]Bad[/h1]\nThe runback is way too long. Music is ok!\n보스까지 가는 길이 너무 길다.")
    assert "The runback is way too long." in s and "보스까지 가는 길이 너무 길다." in s
    assert all(len(x) >= 12 for x in s)
