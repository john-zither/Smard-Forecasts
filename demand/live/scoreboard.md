# Live scoreboard

Forecasts issued at 12:00 (Europe/Berlin) the day before; each day's forecast is committed to
`forecasts/<day>.csv` before the outcome is known. nMAE = mean absolute error / mean actual load.

37 day(s) scored, 2026-11-01 → 2026-12-13.

| region | this model | SMARD | error vs SMARD |
|---|---|---|---|
| DE | 1.89% | 4.10% | -54% |
| 50Hertz | 4.13% | 8.47% | -51% |
| Amprion | 2.39% | 5.14% | -54% |
| TenneT | 3.04% | 5.54% | -45% |
| TransnetBW | 2.79% | 3.49% | -20% |

Uncertainty bands, share of quarter-hours inside (target 50% / 90%):

| region | days | 50% band | 90% band |
|---|---|---|---|
| DE | 26 | 52% | 91% |
| 50Hertz | 26 | 40% | 84% |
| Amprion | 26 | 67% | 98% |
| TenneT | 26 | 50% | 90% |
| TransnetBW | 26 | 46% | 89% |
