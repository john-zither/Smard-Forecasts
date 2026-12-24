# Live scoreboard

Forecasts issued at 12:00 (Europe/Berlin) the day before; each day's forecast is committed to
`forecasts/<day>.csv` before the outcome is known. nMAE = mean absolute error / mean actual load.

47 day(s) scored, 2026-11-01 → 2026-12-23.

| region | this model | SMARD | error vs SMARD |
|---|---|---|---|
| DE | 2.14% | 3.71% | -42% |
| 50Hertz | 4.30% | 7.72% | -44% |
| Amprion | 2.39% | 5.02% | -53% |
| TenneT | 3.41% | 5.44% | -37% |
| TransnetBW | 2.85% | 3.58% | -20% |

Uncertainty bands, share of quarter-hours inside (target 50% / 90%):

| region | days | 50% band | 90% band |
|---|---|---|---|
| DE | 36 | 46% | 87% |
| 50Hertz | 36 | 42% | 87% |
| Amprion | 36 | 62% | 96% |
| TenneT | 36 | 46% | 85% |
| TransnetBW | 36 | 43% | 87% |
