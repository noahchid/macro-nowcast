import json
from datetime import date

import pandas as pd

from gdp.nowcast_hf.compute import NowcastOutput, RowOut
from gdp.nowcast_hf.headline import HeadlineResult
from gdp.nowcast_hf.publish import publish, to_signal
from shared.signal import MacroSignal


def _out(day=date(2026, 11, 15), value=1.8, ci=(0.9, 2.7), missing=()):
    rows = {"pce": RowOut(1.2, {}, {}, [], {}), "gov": RowOut(0.3, {}, {}, [], {}, kind_used="ar_only")}
    return NowcastOutput(day, pd.Timestamp("2026-10-01"), rows,
                         HeadlineResult(value, "partial" if missing else "complete", list(missing), {}),
                         ci, {"eia": "2026-11-01"})


def test_signal_shape():
    s = to_signal(_out(missing=["inv"]))
    assert (s.system, s.target_period, s.date) == ("gdp_nowcast", "2026-Q4", "2026-11-15")
    assert (s.point_estimate, s.ci_lower, s.ci_upper) == (1.8, 0.9, 2.7)
    c = s.components
    assert c["rows"]["gov"] == {"value": 0.3, "kind_used": "ar_only", "features": {}, "coefs": {},
                                "inputs_used": [], "last_obs": {}}
    assert c["headline_status"] == "partial" and c["missing"] == ["inv"]
    assert c["stale_sources"] == {"eia": "2026-11-01"}


def test_missing_ci_serialises_as_null(tmp_path):
    publish(_out(ci=None), signals_dir=tmp_path, history=tmp_path / "h.csv")
    d = json.loads((tmp_path / "gdp_nowcast.json").read_text())
    assert d["ci_lower"] is None and d["ci_upper"] is None
    assert MacroSignal.from_json(tmp_path / "gdp_nowcast.json").system == "gdp_nowcast"


def test_history_same_day_rerun_replaces(tmp_path):
    h = tmp_path / "h.csv"
    publish(_out(), signals_dir=tmp_path, history=h)
    publish(_out(day=date(2026, 11, 16), value=2.0), signals_dir=tmp_path, history=h)
    publish(_out(value=1.5, missing=["inv"]), signals_dir=tmp_path, history=h)
    df = pd.read_csv(h, keep_default_na=False)
    assert list(df["date"]) == ["2026-11-15", "2026-11-16"]
    assert df.loc[0, "nowcast"] == 1.5 and df.loc[0, "missing"] == "inv"
    assert df.loc[1, "missing"] == ""
    assert list(df.columns) == ["date", "target_quarter", "nowcast", "ci_lower", "ci_upper",
                                "status", "missing", "pce", "gov"]


def test_gdp_json_untouched(tmp_path):
    gdp = tmp_path / "gdp.json"
    gdp.write_bytes(b'{"system": "gdp", "point_estimate": 2.1}\n')
    before = gdp.read_bytes()
    publish(_out(), signals_dir=tmp_path, history=tmp_path / "h.csv")
    assert gdp.read_bytes() == before
    assert (tmp_path / "gdp_nowcast.json").exists()


def test_signal_rows_carry_inputs_and_are_strict_json(tmp_path):
    import numpy as np

    rows = {
        "pce": RowOut(1.2, {"auto_sales": 15.9, "eia_gasoline_supplied": float("nan"), "ar_pce": np.float64(1.0)},
                      {"const": 0.5, "auto_sales": np.float64(0.03), "eia_gasoline_supplied": float("inf"),
                       "ar_pce": 0.2},
                      ["auto_sales", "eia_gasoline_supplied"],
                      {"auto_sales": "2026-10-01", "eia_gasoline_supplied": "2026-11-07"}),
        "inv": RowOut(float("nan"), {}, {}, [], {}, ""),
    }
    out = NowcastOutput(date(2026, 11, 15), pd.Timestamp("2026-10-01"), rows,
                        HeadlineResult(1.2, "partial", ["inv"], {}), (0.5, 2.0), {})
    publish(out, signals_dir=tmp_path, history=tmp_path / "h.csv")
    text = (tmp_path / "gdp_nowcast.json").read_text()
    assert "NaN" not in text and "Infinity" not in text
    d = json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    pce = d["components"]["rows"]["pce"]
    assert pce["features"] == {"auto_sales": 15.9, "eia_gasoline_supplied": None, "ar_pce": 1.0}
    assert pce["coefs"] == {"const": 0.5, "auto_sales": 0.03, "eia_gasoline_supplied": None, "ar_pce": 0.2}
    assert pce["inputs_used"] == ["auto_sales", "eia_gasoline_supplied"]
    assert pce["last_obs"] == {"auto_sales": "2026-10-01", "eia_gasoline_supplied": "2026-11-07"}
    assert d["components"]["rows"]["inv"]["value"] is None
