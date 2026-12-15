# Live scoreboard

Forecasts issued at 12:00 (Europe/Berlin) the day before; each day's forecast is committed to
`forecasts/<day>.csv` before the outcome is known. nMAE = mean absolute error / mean actual load.

38 day(s) scored, 2026-11-01 → 2026-12-14.

| region | this model | SMARD | error vs SMARD |
|---|---|---|---|
| DE | 1.90% | 4.05% | -53% |
| 50Hertz | 4.12% | 8.46% | -51% |
| Amprion | 2.36% | 5.13% | -54% |
| TenneT | 3.04% | 5.59% | -45% |
| TransnetBW | 2.80% | 3.51% | -20% |

Uncertainty bands, share of quarter-hours inside (target 50% / 90%):

| region | days | 50% band | 90% band |
|---|---|---|---|
| DE | 27 | 52% | 91% |
| 50Hertz | 27 | 41% | 84% |
| Amprion | 27 | 67% | 98% |
| TenneT | 27 | 50% | 90% |
| TransnetBW | 27 | 45% | 88% |
