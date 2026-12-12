# Live scoreboard

Forecasts issued at 12:00 (Europe/Berlin) the day before; each day's forecast is committed to
`forecasts/<day>.csv` before the outcome is known. nMAE = mean absolute error / mean actual load.

35 day(s) scored, 2026-11-01 → 2026-12-11.

| region | this model | SMARD | error vs SMARD |
|---|---|---|---|
| DE | 1.86% | 4.16% | -55% |
| 50Hertz | 3.94% | 8.35% | -53% |
| Amprion | 2.43% | 5.08% | -52% |
| TenneT | 3.00% | 5.30% | -43% |
| TransnetBW | 2.80% | 3.50% | -20% |

Uncertainty bands, share of quarter-hours inside (target 50% / 90%):

| region | days | 50% band | 90% band |
|---|---|---|---|
| DE | 24 | 54% | 92% |
| 50Hertz | 24 | 42% | 85% |
| Amprion | 24 | 66% | 98% |
| TenneT | 24 | 50% | 91% |
| TransnetBW | 24 | 45% | 89% |
