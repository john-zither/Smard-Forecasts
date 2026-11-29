# Live scoreboard

Forecasts issued at 12:00 (Europe/Berlin) the day before; each day's forecast is committed to
`forecasts/<day>.csv` before the outcome is known. nMAE = mean absolute error / mean actual load.

22 day(s) scored, 2026-11-01 → 2026-11-28.

| region | this model | SMARD | error vs SMARD |
|---|---|---|---|
| DE | 1.81% | 3.71% | -51% |
| 50Hertz | 4.04% | 7.18% | -44% |
| Amprion | 2.46% | 4.72% | -48% |
| TenneT | 3.13% | 5.31% | -41% |
| TransnetBW | 2.92% | 3.76% | -22% |

Uncertainty bands, share of quarter-hours inside (target 50% / 90%):

| region | days | 50% band | 90% band |
|---|---|---|---|
| DE | 11 | 61% | 95% |
| 50Hertz | 11 | 42% | 84% |
| Amprion | 11 | 74% | 99% |
| TenneT | 11 | 49% | 87% |
| TransnetBW | 11 | 45% | 89% |
