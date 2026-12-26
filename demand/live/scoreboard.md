# Live scoreboard

Forecasts issued at 12:00 (Europe/Berlin) the day before; each day's forecast is committed to
`forecasts/<day>.csv` before the outcome is known. nMAE = mean absolute error / mean actual load.

49 day(s) scored, 2026-11-01 → 2026-12-25.

| region | this model | SMARD | error vs SMARD |
|---|---|---|---|
| DE | 2.24% | 3.79% | -41% |
| 50Hertz | 4.54% | 8.04% | -44% |
| Amprion | 2.43% | 5.11% | -53% |
| TenneT | 3.56% | 5.66% | -37% |
| TransnetBW | 2.85% | 3.67% | -22% |

Uncertainty bands, share of quarter-hours inside (target 50% / 90%):

| region | days | 50% band | 90% band |
|---|---|---|---|
| DE | 38 | 46% | 85% |
| 50Hertz | 38 | 42% | 85% |
| Amprion | 38 | 61% | 96% |
| TenneT | 38 | 45% | 84% |
| TransnetBW | 38 | 44% | 88% |
