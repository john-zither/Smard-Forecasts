# Live scoreboard

Forecasts issued at 12:00 (Europe/Berlin) the day before; each day's forecast is committed to
`forecasts/<day>.csv` before the outcome is known. nMAE = mean absolute error / mean actual load.

43 day(s) scored, 2026-11-01 → 2026-12-19.

| region | this model | SMARD | error vs SMARD |
|---|---|---|---|
| DE | 2.02% | 3.89% | -48% |
| 50Hertz | 4.21% | 7.96% | -47% |
| Amprion | 2.32% | 5.11% | -55% |
| TenneT | 3.37% | 5.66% | -40% |
| TransnetBW | 2.81% | 3.58% | -21% |

Uncertainty bands, share of quarter-hours inside (target 50% / 90%):

| region | days | 50% band | 90% band |
|---|---|---|---|
| DE | 32 | 49% | 89% |
| 50Hertz | 32 | 41% | 86% |
| Amprion | 32 | 65% | 97% |
| TenneT | 32 | 47% | 85% |
| TransnetBW | 32 | 44% | 89% |
