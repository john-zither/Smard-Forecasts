# Live scoreboard

Forecasts issued at 12:00 (Europe/Berlin) the day before; each day's forecast is committed to
`forecasts/<day>.csv` before the outcome is known. nMAE = mean absolute error / mean actual load.

44 day(s) scored, 2026-11-01 → 2026-12-20.

| region | this model | SMARD | error vs SMARD |
|---|---|---|---|
| DE | 1.98% | 3.83% | -48% |
| 50Hertz | 4.20% | 7.99% | -47% |
| Amprion | 2.31% | 5.13% | -55% |
| TenneT | 3.31% | 5.52% | -40% |
| TransnetBW | 2.80% | 3.55% | -21% |

Uncertainty bands, share of quarter-hours inside (target 50% / 90%):

| region | days | 50% band | 90% band |
|---|---|---|---|
| DE | 33 | 50% | 90% |
| 50Hertz | 33 | 42% | 87% |
| Amprion | 33 | 65% | 98% |
| TenneT | 33 | 48% | 86% |
| TransnetBW | 33 | 44% | 89% |
