# Where a law is scored: salt 72, 1000 questions per cell

**PASSED** against benchmark/marks.toml [scoring].

| Check | Value | Mark | |
| --- | --- | --- | --- |
| ruled_out_cell_max | 0.0150 | <= 0.03 | pass |
| ruled_out_mean | 0.0029 | <= 0.006 | pass |
| by_wrong_cell_max | 0.0030 | <= 0.02 | pass |
| by_wrong_mean | 0.0004 | <= 0.003 | pass |
| wrong_out_mean | 0.7537 | >= 0.7 | pass |
| wrong_out_line_15 | 0.8180 | >= 0.72 | pass |
| bent_15_found | 0.3950 | >= 0.28 | pass |
| reported_line_min | 0.1563 | >= 0.12 | pass |
| reported_medians_min | 0.1315 | >= 0.07 | pass |
| reported_groups_min | 0.2425 | >= 0.15 | pass |
| others_ruled_out_more | 0.0100 | <= 0.03 | pass |
| newly_refused_max | 0.0000 | <= 0.005 | pass |

Scored at the reported constants / at its best: how often the true law is ruled out by one that contains it (10 BIC points ahead), how often by a wrong law with as many constants, and how often it rules that wrong law out. Last, how often the true law is refused as ill-conditioned now and was not before.

| Situation | Runs | True law ruled out by one that contains it | by a wrong one | Wrong law ruled out | Newly refused |
| --- | --- | --- | --- | --- | --- |
| line, absolute | 3 each | 13.4% / 0.4% | 1.1% / 0.2% | 98.0% / 86.7% | 0.0% |
| line, absolute | 5 each | 14.9% / 0.3% | 0.5% / 0.1% | 99.2% / 97.4% | 0.0% |
| line, absolute | 60 at the noisy end | 18.6% / 0.2% | 0.0% / 0.0% | 100.0% / 100.0% | 0.0% |
| line, absolute | 60 at the quiet end | 3.0% / 0.3% | 0.0% / 0.0% | 100.0% / 99.9% | 0.0% |
| exponential, absolute | 3 each | 2.5% / 1.1% | 0.0% / 0.0% | 100.0% / 100.0% | 0.0% |
| exponential, absolute | 5 each | 1.6% / 0.2% | 0.0% / 0.0% | 100.0% / 100.0% | 0.0% |
| exponential, absolute | 60 at the noisy end | 1.9% / 0.1% | 0.0% / 0.0% | 100.0% / 100.0% | 0.0% |
| exponential, absolute | 60 at the quiet end | 1.0% / 0.2% | 0.0% / 0.0% | 100.0% / 100.0% | 0.0% |
| power, shot | 3 each | 2.5% / 0.7% | 0.7% / 0.3% | 77.2% / 66.4% | 0.0% |
| power, shot | 5 each | 1.1% / 0.3% | 0.2% / 0.0% | 93.7% / 90.5% | 0.0% |
| power, shot | 60 at the noisy end | 0.9% / 0.2% | 0.0% / 0.0% | 99.6% / 98.9% | 0.0% |
| power, shot | 60 at the quiet end | 0.8% / 0.2% | 0.0% / 0.0% | 100.0% / 100.0% | 0.0% |
| line, 15% | 3 each | 4.9% / 0.1% | 3.2% / 0.2% | 77.5% / 51.9% | 0.0% |
| line, 15% | 5 each | 6.6% / 0.0% | 2.4% / 0.1% | 89.9% / 81.8% | 0.0% |
| line, 15% | 60 at the noisy end | 6.2% / 0.1% | 0.8% / 0.0% | 95.9% / 94.8% | 0.0% |
| line, 15% | 60 at the quiet end | 1.7% / 0.1% | 0.2% / 0.0% | 99.4% / 98.4% | 0.0% |
| line, 30% | 3 each | 7.8% / 0.8% | 7.6% / 0.0% | 27.0% / 3.0% | 0.0% |
| line, 30% | 5 each | 5.9% / 0.0% | 6.6% / 0.1% | 47.5% / 9.4% | 0.0% |
| line, 30% | 60 at the noisy end | 6.8% / 0.4% | 5.7% / 0.0% | 64.2% / 30.2% | 0.0% |
| line, 30% | 60 at the quiet end | 1.8% / 0.4% | 0.8% / 0.3% | 84.3% / 53.7% | 0.0% |
| constant | 3 each | 2.6% / 1.5% | - / - | - / - | 0.0% |
| constant | 5 each | 0.5% / 0.2% | - / - | - / - | 0.0% |
| constant | 60 at the noisy end | 0.9% / 0.9% | - / - | - / - | 0.0% |
| constant | 60 at the quiet end | 0.1% / 0.1% | - / - | - / - | 0.0% |
| whole numbers | 3 each | 12.4% / 0.8% | 0.1% / 0.2% | 99.9% / 99.7% | 0.0% |
| whole numbers | 5 each | 9.6% / 0.0% | 0.0% / 0.0% | 100.0% / 100.0% | 0.0% |
| whole numbers | 60 at the noisy end | 10.0% / 0.1% | 0.0% / 0.0% | 100.0% / 100.0% | 0.0% |
| whole numbers | 60 at the quiet end | 2.1% / 0.2% | 0.0% / 0.0% | 100.0% / 100.0% | 0.0% |
| power, relative | 3 each | 1.8% / 0.6% | 0.2% / 0.0% | 0.6% / 0.0% | 0.0% |
| power, relative | 5 each | 0.1% / 0.1% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% |
| power, relative | 60 at the noisy end | 0.1% / 0.1% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% |
| power, relative | 60 at the quiet end | 0.4% / 0.2% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% |
| one loud setting (no power of the mean) | 3 each | 5.4% / 0.8% | 0.2% / 0.1% | 15.7% / 2.2% | 0.0% |
| one loud setting (no power of the mean) | 5 each | 3.7% / 0.1% | 0.1% / 0.0% | 14.9% / 1.2% | 0.0% |
| one loud setting (no power of the mean) | 60 at the two ends | 2.7% / 3.7% | 0.9% / 0.9% | 36.0% / 29.8% | 0.0% |
| one loud setting (no power of the mean) | 60 at the middle | 0.1% / 0.0% | 0.0% / 0.0% | 0.6% / 0.0% | 0.0% |
| loud, linear (no power of the mean) | 3 each | 7.7% / 3.2% | 1.1% / 0.3% | 79.0% / 65.8% | 0.0% |
| loud, linear (no power of the mean) | 5 each | 5.7% / 1.5% | 0.2% / 0.0% | 95.3% / 92.0% | 0.0% |
| loud, linear (no power of the mean) | 60 at the two ends | 14.1% / 13.7% | 0.0% / 0.0% | 100.0% / 100.0% | 0.0% |
| loud, linear (no power of the mean) | 60 at the middle | 12.7% / 0.1% | 0.0% / 0.1% | 99.9% / 76.7% | 0.0% |
| least in the middle (no power of the mean) | 3 each | 5.9% / 5.4% | 2.1% / 1.8% | 12.1% / 9.6% | 0.0% |
| least in the middle (no power of the mean) | 5 each | 2.9% / 2.7% | 1.4% / 1.1% | 16.4% / 14.0% | 0.0% |
| least in the middle (no power of the mean) | 60 at the two ends | 0.0% / 0.0% | 0.0% / 0.0% | 1.0% / 1.0% | 0.0% |
| least in the middle (no power of the mean) | 60 at the middle | 28.7% / 21.9% | 15.4% / 11.6% | 64.7% / 59.9% | 0.0% |
| medians | 12 each | 13.0% / 0.1% | 0.0% / 0.0% | 100.0% / 100.0% | 0.0% |
| medians | 60 at the noisy end | 13.3% / 0.0% | 0.0% / 0.0% | 100.0% / 100.0% | 0.0% |
| medians | 60 at the quiet end | 7.8% / 0.0% | 0.0% / 0.0% | 100.0% / 100.0% | 0.0% |
| groups | 5 each | 21.6% / 0.0% | 0.0% / 0.0% | 100.0% / 100.0% | 0.0% |
| groups | 60 at the noisy end | 26.9% / 0.2% | 0.0% / 0.0% | 100.0% / 100.0% | 0.0% |
| groups | 60 at the quiet end | 2.0% / 0.0% | 0.0% / 0.0% | 100.0% / 100.0% | 0.0% |

Where the law with a constant more is the true one: how often it is found, ten points ahead of the straight line.

| Situation | Runs | Found |
| --- | --- | --- |
| bent, 15% | 3 each | 42.4% / 22.2% |
| bent, 15% | 5 each | 64.0% / 39.5% |
| bent, 15% | 60 at the noisy end | 91.0% / 75.7% |
| bent, 15% | 60 at the quiet end | 84.8% / 73.6% |
| bent, 30% | 3 each | 11.0% / 1.9% |
| bent, 30% | 5 each | 13.6% / 3.4% |
| bent, 30% | 60 at the noisy end | 31.7% / 6.7% |
| bent, 30% | 60 at the quiet end | 11.9% / 7.6% |

A true law whose terms nearly cancel: how often it was refused as ill-conditioned already, and how often it is now and was not.

| Situation | Runs | Refused before | Newly refused |
| --- | --- | --- | --- |
| near a logarithm | 3 each | 12.2% | 10.2% |
| near a logarithm | 5 each | 14.3% | 6.1% |
| near a logarithm | 60 at the noisy end | 11.7% | 3.2% |
| near a logarithm | 60 at the quiet end | 12.1% | 2.7% |

Kepler b3f563202da14120cf3c40da518a55490f408309 (uncommitted changes: False), Python 3.12.3, 4940 s.
