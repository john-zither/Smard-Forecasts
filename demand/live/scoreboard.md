# Live scoreboard

Forecasts issued at 12:00 (Europe/Berlin) the day before; each day's forecast is committed to
`forecasts/<day>.csv` before the outcome is known. nMAE = mean absolute error / mean actual load.

28 day(s) scored, 2026-11-01 → 2026-12-04.

| region | this model | SMARD | error vs SMARD |
|---|---|---|---|
| DE | 1.77% | 4.17% | -58% |
| 50Hertz | 3.71% | 7.86% | -53% |
| Amprion | 2.38% | 5.18% | -54% |
| TenneT | 3.10% | 5.41% | -43% |
| TransnetBW | 2.77% | 3.63% | -24% |

Uncertainty bands, share of quarter-hours inside (target 50% / 90%):

| region | days | 50% band | 90% band |
|---|---|---|---|
| DE | 17 | 60% | 95% |
| 50Hertz | 17 | 47% | 88% |
| Amprion | 17 | 70% | 99% |
| TenneT | 17 | 47% | 90% |
| TransnetBW | 17 | 47% | 90% |
