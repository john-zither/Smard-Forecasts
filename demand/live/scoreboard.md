# Live scoreboard

Forecasts issued at 12:00 (Europe/Berlin) the day before; each day's forecast is committed to
`forecasts/<day>.csv` before the outcome is known. nMAE = mean absolute error / mean actual load.

39 day(s) scored, 2026-11-01 → 2026-12-15.

| region | this model | SMARD | error vs SMARD |
|---|---|---|---|
| DE | 1.95% | 4.00% | -51% |
| 50Hertz | 4.20% | 8.37% | -50% |
| Amprion | 2.33% | 5.05% | -54% |
| TenneT | 3.16% | 5.69% | -44% |
| TransnetBW | 2.81% | 3.58% | -21% |

Uncertainty bands, share of quarter-hours inside (target 50% / 90%):

| region | days | 50% band | 90% band |
|---|---|---|---|
| DE | 28 | 50% | 90% |
| 50Hertz | 28 | 40% | 85% |
| Amprion | 28 | 67% | 98% |
| TenneT | 28 | 48% | 88% |
| TransnetBW | 28 | 44% | 89% |
