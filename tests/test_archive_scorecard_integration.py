from datetime import datetime, timezone

import pandas as pd

from shared.forecast_archive import archive_signal, iter_records
from shared.release_scorecard_report import archived_forecasts
from shared.scorecards import attach_outcomes, summarize


def test_archive_selects_earliest_actual_run_and_preserves_restated_provenance(tmp_path):
    payload = {"system": "labor_claims", "date": "2026-09-11", "target_period": "2026-W37",
               "point_estimate": 220000.0, "ci_lower": 200000.0, "ci_upper": 240000.0}
    args = {"archive_root": tmp_path, "code": {}}
    archive_signal(payload, emitted_at=datetime(2026, 9, 11, 16, tzinfo=timezone.utc), **args)
    archive_signal(dict(payload, point_estimate=210000.0),
                   emitted_at=datetime(2026, 9, 11, 14, tzinfo=timezone.utc), **args)
    archive_signal(dict(payload, point_estimate=205000.0),
                   emitted_at=datetime(2026, 9, 18, 14, tzinfo=timezone.utc), **args)
    forecasts = archived_forecasts(list(iter_records(tmp_path)))
    assert len(forecasts) == 2
    assert set(forecasts.target_period) == {"2026-09-12"}  # ISO week's Saturday
    assert forecasts.query('provenance == "observed_run"').forecast.item() == 210000.0
    assert forecasts.query('provenance == "restated"').forecast.item() == 205000.0
    outcomes = pd.DataFrame([{"target": "icsa", "target_period": "2026-09-12",
        "release_date": "2026-09-17", "actual_first": 212000.0, "actual_revised": 214000.0}])
    scores = attach_outcomes(forecasts, outcomes)
    assert set(scores.horizon) == {"1-7d"}
    result = summarize(scores)
    assert result.query('provenance == "observed_run" and outcome == "first"').mae.item() == 2000.0
    assert set(result.provenance) == {"observed_run", "restated"}


def test_archive_iso_week_year_boundary_and_same_day_release_exclusion(tmp_path):
    payload = {"system": "labor_claims", "date": "2021-01-07", "target_period": "2020-W53",
               "point_estimate": 800000.0, "ci_lower": 700000.0, "ci_upper": 900000.0}
    archive_signal(payload, archive_root=tmp_path, code={},
                   emitted_at=datetime(2021, 1, 7, 12, tzinfo=timezone.utc))
    forecasts = archived_forecasts(list(iter_records(tmp_path)))
    assert forecasts.target_period.item() == "2021-01-02"
    outcomes = pd.DataFrame([{"target": "icsa", "target_period": "2021-01-02",
        "release_date": "2021-01-07", "actual_first": 810000.0, "actual_revised": 820000.0}])
    scored = attach_outcomes(forecasts, outcomes)
    assert scored.timing_status.item() == "same_day_unverified"
    assert summarize(scored).n_scored.sum() == 0
