import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reviewtrace.split import allocate, build_splits, playtime_bucket  # noqa: E402

DAY = 86400
T0 = 1760400000  # 2025-10-14 00:00 UTC


def make_rows():
    rng = random.Random(1)
    rows, i = [], 0
    for day_off, n in ((0, 300), (30, 250), (100, 400)):  # 묶음 A, 묶음 B, 묶음 밖
        for _ in range(n):
            rows.append({"recommendationid": str(i), "language": "koreana" if i % 10 == 0 else "english",
                         "playtime_at_review_min": rng.choice([None, 60, 600, 3000]),
                         "timestamp_created": T0 + (day_off + rng.randint(0, 5)) * DAY})
            i += 1
    return rows


BUNDLES = {"A": ("2025-10-14", "2025-11-06"), "B": ("2025-11-07", "2025-12-06")}


def test_playtime_bucket():
    assert [playtime_bucket(x) for x in (None, 119, 120, 1199, 1200)] == ["모름", "2h미만", "2-20h", "2-20h", "20h이상"]


def test_allocate_sums_and_proportional():
    q = allocate({"a": 90, "b": 9, "c": 1}, 10)
    assert sum(q.values()) == 10 and q["a"] == 9


def test_splits_counts_no_overlap_and_deterministic():
    out, s = build_splits(make_rows(), BUNDLES)
    c = Counter((x["split"], x["period"]) for x in out)
    assert c == {("eval-v1", "A"): 100, ("eval-v1", "B"): 100, ("dev-v1", "묶음 밖"): 50}
    assert s["id_overlap_dev_eval"] == 0 and s["duplicate_ids"] == 0
    assert all("review" not in x for x in out)
    out2, _ = build_splits(make_rows(), BUNDLES)
    assert [x["review_id"] for x in out] == [x["review_id"] for x in out2]


def test_language_stratified():
    out, _ = build_splits(make_rows(), BUNDLES)
    ko = sum(1 for x in out if x["split"] == "eval-v1" and x["period"] == "A" and x["language"] == "koreana")
    assert ko == 10  # 모집단 10%
