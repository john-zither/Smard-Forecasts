# Live scoreboard

Forecasts issued at 12:00 (Europe/Berlin) the day before; each day's forecast is committed to
`forecasts/<day>.csv` before the outcome is known. nMAE = mean absolute error / mean actual load.

23 day(s) scored, 2026-11-01 → 2026-11-29.

| region | this model | SMARD | error vs SMARD |
|---|---|---|---|
| DE | 1.80% | 3.72% | -52% |
| 50Hertz | 3.98% | 7.09% | -44% |
| Amprion | 2.48% | 4.76% | -48% |
| TenneT | 3.06% | 5.35% | -43% |
| TransnetBW | 2.91% | 3.72% | -22% |

Uncertainty bands, share of quarter-hours inside (target 50% / 90%):

| region | days | 50% band | 90% band |
|---|---|---|---|
| DE | 12 | 62% | 95% |
| 50Hertz | 12 | 43% | 85% |
| Amprion | 12 | 73% | 99% |
| TenneT | 12 | 52% | 88% |
| TransnetBW | 12 | 46% | 89% |
