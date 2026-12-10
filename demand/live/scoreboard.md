# Live scoreboard

Forecasts issued at 12:00 (Europe/Berlin) the day before; each day's forecast is committed to
`forecasts/<day>.csv` before the outcome is known. nMAE = mean absolute error / mean actual load.

33 day(s) scored, 2026-11-01 → 2026-12-09.

| region | this model | SMARD | error vs SMARD |
|---|---|---|---|
| DE | 1.84% | 4.32% | -57% |
| 50Hertz | 3.86% | 8.54% | -55% |
| Amprion | 2.43% | 5.14% | -53% |
| TenneT | 2.99% | 5.20% | -42% |
| TransnetBW | 2.89% | 3.63% | -21% |

Uncertainty bands, share of quarter-hours inside (target 50% / 90%):

| region | days | 50% band | 90% band |
|---|---|---|---|
| DE | 22 | 55% | 93% |
| 50Hertz | 22 | 43% | 85% |
| Amprion | 22 | 67% | 98% |
| TenneT | 22 | 50% | 92% |
| TransnetBW | 22 | 43% | 88% |
