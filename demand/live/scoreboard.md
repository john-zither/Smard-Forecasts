# Live scoreboard

Forecasts issued at 12:00 (Europe/Berlin) the day before; each day's forecast is committed to
`forecasts/<day>.csv` before the outcome is known. nMAE = mean absolute error / mean actual load.

30 day(s) scored, 2026-11-01 → 2026-12-06.

| region | this model | SMARD | error vs SMARD |
|---|---|---|---|
| DE | 1.88% | 4.31% | -56% |
| 50Hertz | 3.93% | 8.02% | -51% |
| Amprion | 2.49% | 5.33% | -53% |
| TenneT | 3.04% | 5.33% | -43% |
| TransnetBW | 2.82% | 3.59% | -22% |

Uncertainty bands, share of quarter-hours inside (target 50% / 90%):

| region | days | 50% band | 90% band |
|---|---|---|---|
| DE | 19 | 55% | 93% |
| 50Hertz | 19 | 42% | 83% |
| Amprion | 19 | 66% | 99% |
| TenneT | 19 | 50% | 91% |
| TransnetBW | 19 | 44% | 90% |
