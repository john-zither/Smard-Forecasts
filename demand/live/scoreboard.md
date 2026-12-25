# Live scoreboard

Forecasts issued at 12:00 (Europe/Berlin) the day before; each day's forecast is committed to
`forecasts/<day>.csv` before the outcome is known. nMAE = mean absolute error / mean actual load.

48 day(s) scored, 2026-11-01 → 2026-12-24.

| region | this model | SMARD | error vs SMARD |
|---|---|---|---|
| DE | 2.22% | 3.80% | -42% |
| 50Hertz | 4.55% | 8.08% | -44% |
| Amprion | 2.40% | 5.06% | -53% |
| TenneT | 3.51% | 5.50% | -36% |
| TransnetBW | 2.86% | 3.67% | -22% |

Uncertainty bands, share of quarter-hours inside (target 50% / 90%):

| region | days | 50% band | 90% band |
|---|---|---|---|
| DE | 37 | 46% | 86% |
| 50Hertz | 37 | 41% | 85% |
| Amprion | 37 | 62% | 96% |
| TenneT | 37 | 45% | 84% |
| TransnetBW | 37 | 43% | 87% |
