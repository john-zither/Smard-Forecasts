# Live scoreboard

Forecasts issued at 12:00 (Europe/Berlin) the day before; each day's forecast is committed to
`forecasts/<day>.csv` before the outcome is known. nMAE = mean absolute error / mean actual load.

36 day(s) scored, 2026-11-01 → 2026-12-12.

| region | this model | SMARD | error vs SMARD |
|---|---|---|---|
| DE | 1.87% | 4.08% | -54% |
| 50Hertz | 4.04% | 8.26% | -51% |
| Amprion | 2.41% | 5.12% | -53% |
| TenneT | 3.01% | 5.36% | -44% |
| TransnetBW | 2.82% | 3.50% | -19% |

Uncertainty bands, share of quarter-hours inside (target 50% / 90%):

| region | days | 50% band | 90% band |
|---|---|---|---|
| DE | 25 | 53% | 92% |
| 50Hertz | 25 | 41% | 84% |
| Amprion | 25 | 66% | 98% |
| TenneT | 25 | 50% | 91% |
| TransnetBW | 25 | 44% | 89% |
