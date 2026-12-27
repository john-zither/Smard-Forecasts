# Live scoreboard

Forecasts issued at 12:00 (Europe/Berlin) the day before; each day's forecast is committed to
`forecasts/<day>.csv` before the outcome is known. nMAE = mean absolute error / mean actual load.

50 day(s) scored, 2026-11-01 → 2026-12-26.

| region | this model | SMARD | error vs SMARD |
|---|---|---|---|
| DE | 2.26% | 3.78% | -40% |
| 50Hertz | 4.55% | 8.07% | -44% |
| Amprion | 2.46% | 5.18% | -53% |
| TenneT | 3.59% | 5.73% | -37% |
| TransnetBW | 2.86% | 3.79% | -25% |

Uncertainty bands, share of quarter-hours inside (target 50% / 90%):

| region | days | 50% band | 90% band |
|---|---|---|---|
| DE | 39 | 45% | 85% |
| 50Hertz | 39 | 43% | 85% |
| Amprion | 39 | 60% | 95% |
| TenneT | 39 | 44% | 84% |
| TransnetBW | 39 | 44% | 87% |
