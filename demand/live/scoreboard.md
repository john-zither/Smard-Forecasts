# Live scoreboard

Forecasts issued at 12:00 (Europe/Berlin) the day before; each day's forecast is committed to
`forecasts/<day>.csv` before the outcome is known. nMAE = mean absolute error / mean actual load.

51 day(s) scored, 2026-11-01 → 2026-12-27.

| region | this model | SMARD | error vs SMARD |
|---|---|---|---|
| DE | 2.35% | 3.81% | -38% |
| 50Hertz | 4.74% | 8.34% | -43% |
| Amprion | 2.56% | 5.18% | -51% |
| TenneT | 3.63% | 5.74% | -37% |
| TransnetBW | 2.85% | 3.81% | -25% |

Uncertainty bands, share of quarter-hours inside (target 50% / 90%):

| region | days | 50% band | 90% band |
|---|---|---|---|
| DE | 40 | 44% | 84% |
| 50Hertz | 40 | 42% | 83% |
| Amprion | 40 | 59% | 93% |
| TenneT | 40 | 43% | 84% |
| TransnetBW | 40 | 44% | 88% |
