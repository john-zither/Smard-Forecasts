# Live scoreboard

Forecasts issued at 12:00 (Europe/Berlin) the day before; each day's forecast is committed to
`forecasts/<day>.csv` before the outcome is known. nMAE = mean absolute error / mean actual load.

45 day(s) scored, 2026-11-01 → 2026-12-21.

| region | this model | SMARD | error vs SMARD |
|---|---|---|---|
| DE | 2.07% | 3.80% | -46% |
| 50Hertz | 4.27% | 7.89% | -46% |
| Amprion | 2.40% | 5.09% | -53% |
| TenneT | 3.34% | 5.48% | -39% |
| TransnetBW | 2.84% | 3.55% | -20% |

Uncertainty bands, share of quarter-hours inside (target 50% / 90%):

| region | days | 50% band | 90% band |
|---|---|---|---|
| DE | 34 | 48% | 88% |
| 50Hertz | 34 | 42% | 87% |
| Amprion | 34 | 63% | 96% |
| TenneT | 34 | 47% | 86% |
| TransnetBW | 34 | 44% | 88% |
