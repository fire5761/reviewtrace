import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reviewtrace.ab_assign import assign, bucket, sample_size, srm_check  # noqa: E402


def test_assignment_is_sticky_and_balanced():
    ids = [f"acct-{i}" for i in range(4000)]
    assert all(assign(i) == assign(i) for i in ids[:100])
    c = Counter(assign(i) for i in ids)
    assert abs(c["A"] / 4000 - 0.5) < 0.03
    assert all(0 <= bucket(i) < 100 for i in ids[:100])
    assert assign("acct-1", "other-exp") in ("A", "B")


def test_srm():
    assert not srm_check(500, 500)["srm"]
    assert srm_check(560, 440)["srm"]
    assert abs(srm_check(520, 480)["chi2"] - 1.6) < 1e-9


def test_sample_size_matches_plan():
    n = sample_size(0.40, 0.50)
    assert 380 <= n <= 395
