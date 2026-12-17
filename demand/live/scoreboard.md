# Live scoreboard

Forecasts issued at 12:00 (Europe/Berlin) the day before; each day's forecast is committed to
`forecasts/<day>.csv` before the outcome is known. nMAE = mean absolute error / mean actual load.

40 day(s) scored, 2026-11-01 → 2026-12-16.

| region | this model | SMARD | error vs SMARD |
|---|---|---|---|
| DE | 2.00% | 4.00% | -50% |
| 50Hertz | 4.20% | 8.27% | -49% |
| Amprion | 2.35% | 4.98% | -53% |
| TenneT | 3.28% | 5.76% | -43% |
| TransnetBW | 2.81% | 3.64% | -23% |

Uncertainty bands, share of quarter-hours inside (target 50% / 90%):

| region | days | 50% band | 90% band |
|---|---|---|---|
| DE | 29 | 50% | 89% |
| 50Hertz | 29 | 40% | 85% |
| Amprion | 29 | 66% | 97% |
| TenneT | 29 | 47% | 87% |
| TransnetBW | 29 | 44% | 88% |
