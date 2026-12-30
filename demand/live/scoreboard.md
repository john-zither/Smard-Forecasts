# Live scoreboard

Forecasts issued at 12:00 (Europe/Berlin) the day before; each day's forecast is committed to
`forecasts/<day>.csv` before the outcome is known. nMAE = mean absolute error / mean actual load.

53 day(s) scored, 2026-11-01 → 2026-12-29.

| region | this model | SMARD | error vs SMARD |
|---|---|---|---|
| DE | 2.45% | 3.94% | -38% |
| 50Hertz | 5.06% | 8.67% | -42% |
| Amprion | 2.64% | 5.22% | -49% |
| TenneT | 3.63% | 5.90% | -38% |
| TransnetBW | 2.83% | 3.88% | -27% |

Uncertainty bands, share of quarter-hours inside (target 50% / 90%):

| region | days | 50% band | 90% band |
|---|---|---|---|
| DE | 42 | 43% | 83% |
| 50Hertz | 42 | 40% | 82% |
| Amprion | 42 | 57% | 93% |
| TenneT | 42 | 44% | 85% |
| TransnetBW | 42 | 45% | 88% |
