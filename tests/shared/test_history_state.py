import pandas as pd


def test_gdp_history_is_idempotent_and_yesterday_excludes_same_day(tmp_path):
    from gdp.nowcast.news_decomposition import save_nowcast, load_yesterday_nowcast

    current = tmp_path / "current.csv"
    history = tmp_path / "history.csv"
    save_nowcast({"pce_goods": 1.0}, 2.0, "2026-08-07", current, history)
    save_nowcast({"pce_goods": 1.1}, 2.1, "2026-08-10", current, history)
    save_nowcast({"pce_goods": 1.2}, 2.2, "2026-08-10", current, history)

    frame = pd.read_csv(history)
    assert list(frame["date"]) == ["2026-08-07", "2026-08-10"]
    assert frame.iloc[-1]["headline"] == 2.2
    yesterday = load_yesterday_nowcast(history, before_date="2026-08-10")
    assert yesterday["date"] == "2026-08-07"


def test_labor_history_is_idempotent(tmp_path):
    from labor.nowcast.news_decomposition import save_nowcast

    current = tmp_path / "current.csv"
    history = tmp_path / "history.csv"
    save_nowcast({"claims": 210000}, "2026-08-10", current, history)
    save_nowcast({"claims": 211000}, "2026-08-10", current, history)
    frame = pd.read_csv(history)
    assert len(frame) == 1
    assert frame.iloc[0]["claims"] == 211000
