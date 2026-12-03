# Live scoreboard

Forecasts issued at 12:00 (Europe/Berlin) the day before; each day's forecast is committed to
`forecasts/<day>.csv` before the outcome is known. nMAE = mean absolute error / mean actual load.

26 day(s) scored, 2026-11-01 → 2026-12-02.

| region | this model | SMARD | error vs SMARD |
|---|---|---|---|
| DE | 1.79% | 4.21% | -58% |
| 50Hertz | 3.73% | 7.61% | -51% |
| Amprion | 2.39% | 5.26% | -55% |
| TenneT | 3.08% | 5.50% | -44% |
| TransnetBW | 2.79% | 3.60% | -22% |

Uncertainty bands, share of quarter-hours inside (target 50% / 90%):

| region | days | 50% band | 90% band |
|---|---|---|---|
| DE | 15 | 60% | 95% |
| 50Hertz | 15 | 49% | 87% |
| Amprion | 15 | 74% | 99% |
| TenneT | 15 | 49% | 89% |
| TransnetBW | 15 | 47% | 89% |
