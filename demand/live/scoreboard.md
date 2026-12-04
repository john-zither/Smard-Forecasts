# Live scoreboard

Forecasts issued at 12:00 (Europe/Berlin) the day before; each day's forecast is committed to
`forecasts/<day>.csv` before the outcome is known. nMAE = mean absolute error / mean actual load.

27 day(s) scored, 2026-11-01 → 2026-12-03.

| region | this model | SMARD | error vs SMARD |
|---|---|---|---|
| DE | 1.81% | 4.18% | -57% |
| 50Hertz | 3.69% | 7.76% | -52% |
| Amprion | 2.40% | 5.27% | -55% |
| TenneT | 3.15% | 5.48% | -42% |
| TransnetBW | 2.82% | 3.65% | -23% |

Uncertainty bands, share of quarter-hours inside (target 50% / 90%):

| region | days | 50% band | 90% band |
|---|---|---|---|
| DE | 16 | 59% | 95% |
| 50Hertz | 16 | 49% | 88% |
| Amprion | 16 | 70% | 99% |
| TenneT | 16 | 48% | 88% |
| TransnetBW | 16 | 45% | 89% |
