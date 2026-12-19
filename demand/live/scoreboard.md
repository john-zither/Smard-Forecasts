# Live scoreboard

Forecasts issued at 12:00 (Europe/Berlin) the day before; each day's forecast is committed to
`forecasts/<day>.csv` before the outcome is known. nMAE = mean absolute error / mean actual load.

42 day(s) scored, 2026-11-01 → 2026-12-18.

| region | this model | SMARD | error vs SMARD |
|---|---|---|---|
| DE | 2.03% | 3.93% | -48% |
| 50Hertz | 4.23% | 8.04% | -47% |
| Amprion | 2.34% | 5.07% | -54% |
| TenneT | 3.37% | 5.62% | -40% |
| TransnetBW | 2.84% | 3.60% | -21% |

Uncertainty bands, share of quarter-hours inside (target 50% / 90%):

| region | days | 50% band | 90% band |
|---|---|---|---|
| DE | 31 | 49% | 89% |
| 50Hertz | 31 | 40% | 86% |
| Amprion | 31 | 64% | 97% |
| TenneT | 31 | 47% | 85% |
| TransnetBW | 31 | 43% | 88% |
