# Live scoreboard

Forecasts issued at 12:00 (Europe/Berlin) the day before; each day's forecast is committed to
`forecasts/<day>.csv` before the outcome is known. nMAE = mean absolute error / mean actual load.

32 day(s) scored, 2026-11-01 → 2026-12-08.

| region | this model | SMARD | error vs SMARD |
|---|---|---|---|
| DE | 1.88% | 4.32% | -57% |
| 50Hertz | 3.85% | 8.40% | -54% |
| Amprion | 2.44% | 5.20% | -53% |
| TenneT | 3.04% | 5.29% | -43% |
| TransnetBW | 2.84% | 3.60% | -21% |

Uncertainty bands, share of quarter-hours inside (target 50% / 90%):

| region | days | 50% band | 90% band |
|---|---|---|---|
| DE | 21 | 54% | 93% |
| 50Hertz | 21 | 43% | 85% |
| Amprion | 21 | 66% | 98% |
| TenneT | 21 | 49% | 91% |
| TransnetBW | 21 | 43% | 89% |
