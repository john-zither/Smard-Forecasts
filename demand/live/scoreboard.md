# Live scoreboard

Forecasts issued at 12:00 (Europe/Berlin) the day before; each day's forecast is committed to
`forecasts/<day>.csv` before the outcome is known. nMAE = mean absolute error / mean actual load.

41 day(s) scored, 2026-11-01 → 2026-12-17.

| region | this model | SMARD | error vs SMARD |
|---|---|---|---|
| DE | 1.96% | 3.96% | -50% |
| 50Hertz | 4.23% | 8.14% | -48% |
| Amprion | 2.35% | 4.99% | -53% |
| TenneT | 3.21% | 5.70% | -44% |
| TransnetBW | 2.87% | 3.65% | -22% |

Uncertainty bands, share of quarter-hours inside (target 50% / 90%):

| region | days | 50% band | 90% band |
|---|---|---|---|
| DE | 30 | 50% | 90% |
| 50Hertz | 30 | 40% | 86% |
| Amprion | 30 | 65% | 97% |
| TenneT | 30 | 48% | 87% |
| TransnetBW | 30 | 42% | 88% |
