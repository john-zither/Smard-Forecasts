# Live scoreboard

Forecasts issued at 12:00 (Europe/Berlin) the day before; each day's forecast is committed to
`forecasts/<day>.csv` before the outcome is known. nMAE = mean absolute error / mean actual load.

31 day(s) scored, 2026-11-01 → 2026-12-07.

| region | this model | SMARD | error vs SMARD |
|---|---|---|---|
| DE | 1.87% | 4.30% | -56% |
| 50Hertz | 3.87% | 8.30% | -53% |
| Amprion | 2.44% | 5.25% | -53% |
| TenneT | 3.05% | 5.27% | -42% |
| TransnetBW | 2.83% | 3.61% | -22% |

Uncertainty bands, share of quarter-hours inside (target 50% / 90%):

| region | days | 50% band | 90% band |
|---|---|---|---|
| DE | 20 | 55% | 93% |
| 50Hertz | 20 | 42% | 84% |
| Amprion | 20 | 67% | 99% |
| TenneT | 20 | 49% | 91% |
| TransnetBW | 20 | 44% | 90% |
