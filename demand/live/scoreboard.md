# Live scoreboard

Forecasts issued at 12:00 (Europe/Berlin) the day before; each day's forecast is committed to
`forecasts/<day>.csv` before the outcome is known. nMAE = mean absolute error / mean actual load.

25 day(s) scored, 2026-11-01 → 2026-12-01.

| region | this model | SMARD | error vs SMARD |
|---|---|---|---|
| DE | 1.83% | 3.99% | -54% |
| 50Hertz | 3.81% | 7.45% | -49% |
| Amprion | 2.44% | 5.18% | -53% |
| TenneT | 3.18% | 5.34% | -40% |
| TransnetBW | 2.88% | 3.72% | -22% |

Uncertainty bands, share of quarter-hours inside (target 50% / 90%):

| region | days | 50% band | 90% band |
|---|---|---|---|
| DE | 14 | 58% | 94% |
| 50Hertz | 14 | 47% | 86% |
| Amprion | 14 | 74% | 99% |
| TenneT | 14 | 49% | 87% |
| TransnetBW | 14 | 45% | 88% |
