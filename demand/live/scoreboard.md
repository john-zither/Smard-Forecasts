# Live scoreboard

Forecasts issued at 12:00 (Europe/Berlin) the day before; each day's forecast is committed to
`forecasts/<day>.csv` before the outcome is known. nMAE = mean absolute error / mean actual load.

34 day(s) scored, 2026-11-01 → 2026-12-10.

| region | this model | SMARD | error vs SMARD |
|---|---|---|---|
| DE | 1.86% | 4.23% | -56% |
| 50Hertz | 3.94% | 8.50% | -54% |
| Amprion | 2.42% | 5.06% | -52% |
| TenneT | 3.00% | 5.32% | -44% |
| TransnetBW | 2.84% | 3.56% | -20% |

Uncertainty bands, share of quarter-hours inside (target 50% / 90%):

| region | days | 50% band | 90% band |
|---|---|---|---|
| DE | 23 | 54% | 92% |
| 50Hertz | 23 | 42% | 85% |
| Amprion | 23 | 66% | 98% |
| TenneT | 23 | 50% | 91% |
| TransnetBW | 23 | 44% | 88% |
