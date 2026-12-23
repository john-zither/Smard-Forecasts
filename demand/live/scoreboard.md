# Live scoreboard

Forecasts issued at 12:00 (Europe/Berlin) the day before; each day's forecast is committed to
`forecasts/<day>.csv` before the outcome is known. nMAE = mean absolute error / mean actual load.

46 day(s) scored, 2026-11-01 → 2026-12-22.

| region | this model | SMARD | error vs SMARD |
|---|---|---|---|
| DE | 2.08% | 3.76% | -45% |
| 50Hertz | 4.24% | 7.78% | -46% |
| Amprion | 2.38% | 5.04% | -53% |
| TenneT | 3.35% | 5.44% | -38% |
| TransnetBW | 2.85% | 3.58% | -21% |

Uncertainty bands, share of quarter-hours inside (target 50% / 90%):

| region | days | 50% band | 90% band |
|---|---|---|---|
| DE | 35 | 48% | 88% |
| 50Hertz | 35 | 43% | 87% |
| Amprion | 35 | 63% | 96% |
| TenneT | 35 | 47% | 86% |
| TransnetBW | 35 | 44% | 88% |
