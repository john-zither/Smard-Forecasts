# Live scoreboard

Forecasts issued at 12:00 (Europe/Berlin) the day before; each day's forecast is committed to
`forecasts/<day>.csv` before the outcome is known. nMAE = mean absolute error / mean actual load.

24 day(s) scored, 2026-11-01 → 2026-11-30.

| region | this model | SMARD | error vs SMARD |
|---|---|---|---|
| DE | 1.79% | 3.83% | -53% |
| 50Hertz | 3.93% | 7.16% | -45% |
| Amprion | 2.44% | 5.06% | -52% |
| TenneT | 3.09% | 5.23% | -41% |
| TransnetBW | 2.87% | 3.68% | -22% |

Uncertainty bands, share of quarter-hours inside (target 50% / 90%):

| region | days | 50% band | 90% band |
|---|---|---|---|
| DE | 13 | 61% | 95% |
| 50Hertz | 13 | 43% | 85% |
| Amprion | 13 | 74% | 99% |
| TenneT | 13 | 50% | 88% |
| TransnetBW | 13 | 45% | 88% |
