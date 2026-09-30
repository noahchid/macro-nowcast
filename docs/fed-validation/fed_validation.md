# Fed model initial validation

Model: fed-direction-v3. 179 training meetings; through 2026-07-29.
Expanding-window tests start after 60 meetings. Fixed C=0.1; chronological training only. V3 preprocessing was chosen after historical diagnostics; this is development evidence, not an untouched holdout.
Every training label precedes the forecast cutoff. Macro release vintages strictly precede the forecast date; policy settings use effective-dated target history.
Scheduled meetings only; emergency and cancelled meetings excluded. Probabilities are not separately calibrated.

| Model / lead | Meetings | Accuracy | Brier ↓ | Log loss ↓ |
|---|---:|---:|---:|---:|
| always_hold_d1 | 119 | 75.6% | 0.486 | 1.685 |
| always_hold_d7 | 119 | 75.6% | 0.486 | 1.685 |
| always_hold_d30 | 119 | 75.6% | 0.486 | 1.685 |
| observed_d1 | 119 | 79.0% | 0.291 | 0.478 |
| observed_d7 | 119 | 80.7% | 0.269 | 0.430 |
| observed_d30 | 119 | 81.5% | 0.270 | 0.433 |
| prior_d1 | 119 | 75.6% | 0.416 | 0.740 |
| prior_d7 | 119 | 75.6% | 0.416 | 0.740 |
| prior_d30 | 119 | 75.6% | 0.416 | 0.740 |

One-day observed-model recall by outcome: cut: 22.2% (n=9), hold: 88.9% (n=90), hike: 60.0% (n=20)

Nowcast-enhanced and market: no comparable historical score reported. Their actual saved pre-decision forecasts will be evaluated prospectively.
Daily nowcast CSVs lack immutable generation timestamps; they are not retroactively treated as live Fed forecasts.
A single decision has three lead-time tests; do not pool these as independent meetings.
Initial validation is a research diagnostic, not proof of reliability across future policy regimes.
