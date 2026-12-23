import pandas as pd

from riskbid.data import COLUMNS, load_ticker


def make_fake_fetch(empty=False):
    calls = []

    def fake_fetch(ticker, start, end):
        calls.append(ticker)
        if empty:
            return pd.DataFrame(columns=COLUMNS, index=pd.DatetimeIndex([], name="date"))
        idx = pd.DatetimeIndex(["2026-12-01", "2026-12-02"], name="date")
        return pd.DataFrame({c: [1.0, 2.0] for c in COLUMNS}, index=idx)

    return fake_fetch, calls


def test_first_call_downloads_and_saves(tmp_path):
    fake_fetch, calls = make_fake_fetch()
    out = load_ticker("RY.TO", "2026-12-01", "2026-12-03", cache_dir=tmp_path, fetch=fake_fetch)
    assert calls == ["RY.TO"]
    assert (tmp_path / "RY.TO_2026-12-01_2026-12-03.parquet").exists()
    assert len(out) == 2


def test_second_call_uses_cache(tmp_path):
    fake_fetch, calls = make_fake_fetch()
    first = load_ticker("RY.TO", "2026-12-01", "2026-12-03", cache_dir=tmp_path, fetch=fake_fetch)
    second = load_ticker("RY.TO", "2026-12-01", "2026-12-03", cache_dir=tmp_path, fetch=fake_fetch)
    assert calls == ["RY.TO"]
    pd.testing.assert_frame_equal(first, second)


def test_refresh_downloads_again(tmp_path):
    fake_fetch, calls = make_fake_fetch()
    load_ticker("RY.TO", "2026-12-01", "2026-12-03", cache_dir=tmp_path, fetch=fake_fetch)
    load_ticker(
        "RY.TO", "2026-12-01", "2026-12-03", cache_dir=tmp_path, refresh=True, fetch=fake_fetch
    )
    assert calls == ["RY.TO", "RY.TO"]


def test_empty_download_is_not_cached(tmp_path):
    fake_fetch, calls = make_fake_fetch(empty=True)
    out = load_ticker("BAD", "2026-12-01", "2026-12-03", cache_dir=tmp_path, fetch=fake_fetch)
    assert calls == ["BAD"]
    assert out.empty
    assert not any(tmp_path.iterdir())
