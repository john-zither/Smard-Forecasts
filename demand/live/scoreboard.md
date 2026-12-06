# Live scoreboard

Forecasts issued at 12:00 (Europe/Berlin) the day before; each day's forecast is committed to
`forecasts/<day>.csv` before the outcome is known. nMAE = mean absolute error / mean actual load.

29 day(s) scored, 2026-11-01 → 2026-12-05.

| region | this model | SMARD | error vs SMARD |
|---|---|---|---|
| DE | 1.82% | 4.27% | -57% |
| 50Hertz | 3.83% | 8.07% | -53% |
| Amprion | 2.44% | 5.22% | -53% |
| TenneT | 3.05% | 5.40% | -43% |
| TransnetBW | 2.78% | 3.63% | -24% |

Uncertainty bands, share of quarter-hours inside (target 50% / 90%):

| region | days | 50% band | 90% band |
|---|---|---|---|
| DE | 18 | 58% | 94% |
| 50Hertz | 18 | 44% | 85% |
| Amprion | 18 | 68% | 99% |
| TenneT | 18 | 49% | 90% |
| TransnetBW | 18 | 46% | 90% |
