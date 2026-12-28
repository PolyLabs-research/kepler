# Where a law is scored: salt 74, 1000 questions per cell

**PASSED** against benchmark/marks.toml [scoring].

| Check | Value | Mark | |
| --- | --- | --- | --- |
| ruled_out_cell_max | 0.0160 | <= 0.03 | pass |
| ruled_out_mean | 0.0039 | <= 0.006 | pass |
| by_wrong_cell_max | 0.0040 | <= 0.02 | pass |
| by_wrong_mean | 0.0005 | <= 0.003 | pass |
| wrong_out_mean | 0.7530 | >= 0.7 | pass |
| wrong_out_line_15 | 0.7970 | >= 0.72 | pass |
| bent_15_found | 0.4080 | >= 0.28 | pass |
| reported_line_min | 0.1567 | >= 0.12 | pass |
| reported_medians_min | 0.1190 | >= 0.07 | pass |
| reported_groups_min | 0.2455 | >= 0.15 | pass |
| others_ruled_out_more | 0.0120 | <= 0.03 | pass |
| newly_refused_max | 0.0000 | <= 0.005 | pass |

Scored at the reported constants / at its best: how often the true law is ruled out by one that contains it (10 BIC points ahead), how often by a wrong law with as many constants, and how often it rules that wrong law out. Last, how often the true law is refused as ill-conditioned now and was not before.

| Situation | Runs | True law ruled out by one that contains it | by a wrong one | Wrong law ruled out | Newly refused |
| --- | --- | --- | --- | --- | --- |
| line, absolute | 3 each | 15.3% / 0.9% | 1.6% / 0.2% | 97.0% / 86.8% | 0.0% |
| line, absolute | 5 each | 13.7% / 0.1% | 0.2% / 0.0% | 99.4% / 97.5% | 0.0% |
| line, absolute | 60 at the noisy end | 18.0% / 0.6% | 0.0% / 0.0% | 100.0% / 100.0% | 0.0% |
| line, absolute | 60 at the quiet end | 3.1% / 0.2% | 0.0% / 0.0% | 100.0% / 99.6% | 0.0% |
| exponential, absolute | 3 each | 2.6% / 1.1% | 0.0% / 0.0% | 100.0% / 100.0% | 0.0% |
| exponential, absolute | 5 each | 1.4% / 0.2% | 0.0% / 0.0% | 100.0% / 100.0% | 0.0% |
| exponential, absolute | 60 at the noisy end | 0.9% / 0.0% | 0.0% / 0.0% | 100.0% / 100.0% | 0.0% |
| exponential, absolute | 60 at the quiet end | 1.3% / 0.7% | 0.0% / 0.0% | 100.0% / 100.0% | 0.0% |
| power, shot | 3 each | 3.1% / 1.0% | 0.5% / 0.1% | 76.9% / 66.5% | 0.0% |
| power, shot | 5 each | 1.4% / 0.2% | 0.1% / 0.1% | 92.1% / 88.4% | 0.0% |
| power, shot | 60 at the noisy end | 1.1% / 0.3% | 0.0% / 0.0% | 99.5% / 99.0% | 0.0% |
| power, shot | 60 at the quiet end | 1.1% / 0.3% | 0.0% / 0.0% | 100.0% / 100.0% | 0.0% |
| line, 15% | 3 each | 5.6% / 0.5% | 4.0% / 0.2% | 77.0% / 51.1% | 0.0% |
| line, 15% | 5 each | 6.1% / 0.6% | 2.5% / 0.4% | 90.3% / 79.7% | 0.0% |
| line, 15% | 60 at the noisy end | 8.5% / 0.3% | 1.0% / 0.0% | 96.2% / 95.1% | 0.0% |
| line, 15% | 60 at the quiet end | 1.9% / 0.0% | 0.0% / 0.0% | 99.7% / 98.8% | 0.0% |
| line, 30% | 3 each | 7.0% / 0.8% | 6.7% / 0.3% | 25.5% / 3.2% | 0.0% |
| line, 30% | 5 each | 5.5% / 0.2% | 5.9% / 0.2% | 48.7% / 8.8% | 0.0% |
| line, 30% | 60 at the noisy end | 6.4% / 0.6% | 5.5% / 0.0% | 62.8% / 32.0% | 0.0% |
| line, 30% | 60 at the quiet end | 3.2% / 0.2% | 1.2% / 0.1% | 83.7% / 53.9% | 0.0% |
| constant | 3 each | 2.3% / 1.6% | - / - | - / - | 0.0% |
| constant | 5 each | 0.7% / 0.3% | - / - | - / - | 0.0% |
| constant | 60 at the noisy end | 0.4% / 0.6% | - / - | - / - | 0.0% |
| constant | 60 at the quiet end | 0.2% / 0.2% | - / - | - / - | 0.0% |
| whole numbers | 3 each | 12.7% / 1.1% | 0.0% / 0.2% | 100.0% / 99.7% | 0.0% |
| whole numbers | 5 each | 10.1% / 0.2% | 0.0% / 0.0% | 100.0% / 100.0% | 0.0% |
| whole numbers | 60 at the noisy end | 9.7% / 0.2% | 0.0% / 0.0% | 100.0% / 100.0% | 0.0% |
| whole numbers | 60 at the quiet end | 1.4% / 0.0% | 0.0% / 0.0% | 100.0% / 100.0% | 0.0% |
| power, relative | 3 each | 1.8% / 0.7% | 0.1% / 0.0% | 0.2% / 0.0% | 0.0% |
| power, relative | 5 each | 0.7% / 0.6% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% |
| power, relative | 60 at the noisy end | 0.4% / 0.4% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% |
| power, relative | 60 at the quiet end | 0.2% / 0.1% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% |
| one loud setting (no power of the mean) | 3 each | 6.0% / 1.3% | 0.6% / 0.3% | 16.4% / 2.9% | 0.0% |
| one loud setting (no power of the mean) | 5 each | 4.6% / 0.3% | 0.2% / 0.0% | 15.9% / 1.1% | 0.0% |
| one loud setting (no power of the mean) | 60 at the two ends | 2.3% / 3.5% | 0.6% / 0.5% | 36.4% / 30.8% | 0.0% |
| one loud setting (no power of the mean) | 60 at the middle | 0.3% / 0.0% | 0.0% / 0.0% | 1.4% / 0.0% | 0.0% |
| loud, linear (no power of the mean) | 3 each | 8.0% / 3.6% | 1.7% / 0.6% | 82.7% / 70.3% | 0.0% |
| loud, linear (no power of the mean) | 5 each | 4.8% / 0.8% | 0.4% / 0.1% | 95.8% / 92.4% | 0.0% |
| loud, linear (no power of the mean) | 60 at the two ends | 12.2% / 11.9% | 0.0% / 0.0% | 100.0% / 100.0% | 0.0% |
| loud, linear (no power of the mean) | 60 at the middle | 14.1% / 0.1% | 0.0% / 0.2% | 100.0% / 78.3% | 0.0% |
| least in the middle (no power of the mean) | 3 each | 6.2% / 5.4% | 3.9% / 2.7% | 9.6% / 7.8% | 0.0% |
| least in the middle (no power of the mean) | 5 each | 2.2% / 2.1% | 1.1% / 0.7% | 14.8% / 12.9% | 0.0% |
| least in the middle (no power of the mean) | 60 at the two ends | 0.0% / 0.0% | 0.0% / 0.0% | 1.1% / 1.1% | 0.0% |
| least in the middle (no power of the mean) | 60 at the middle | 25.0% / 19.0% | 13.4% / 9.8% | 64.5% / 59.6% | 0.0% |
| medians | 12 each | 14.5% / 0.0% | 0.0% / 0.0% | 100.0% / 100.0% | 0.0% |
| medians | 60 at the noisy end | 9.3% / 0.0% | 0.0% / 0.0% | 100.0% / 100.0% | 0.0% |
| medians | 60 at the quiet end | 6.5% / 0.1% | 0.0% / 0.0% | 100.0% / 100.0% | 0.0% |
| groups | 5 each | 21.1% / 0.0% | 0.0% / 0.0% | 100.0% / 100.0% | 0.0% |
| groups | 60 at the noisy end | 28.0% / 0.0% | 0.0% / 0.0% | 100.0% / 100.0% | 0.0% |
| groups | 60 at the quiet end | 3.6% / 0.0% | 0.0% / 0.0% | 100.0% / 100.0% | 0.0% |

Where the law with a constant more is the true one: how often it is found, ten points ahead of the straight line.

| Situation | Runs | Found |
| --- | --- | --- |
| bent, 15% | 3 each | 42.9% / 20.5% |
| bent, 15% | 5 each | 65.3% / 40.8% |
| bent, 15% | 60 at the noisy end | 92.2% / 75.1% |
| bent, 15% | 60 at the quiet end | 85.8% / 77.2% |
| bent, 30% | 3 each | 8.9% / 1.9% |
| bent, 30% | 5 each | 15.8% / 3.4% |
| bent, 30% | 60 at the noisy end | 32.5% / 7.3% |
| bent, 30% | 60 at the quiet end | 13.6% / 7.8% |

A true law whose terms nearly cancel: how often it was refused as ill-conditioned already, and how often it is now and was not.

| Situation | Runs | Refused before | Newly refused |
| --- | --- | --- | --- |
| near a logarithm | 3 each | 12.6% | 9.9% |
| near a logarithm | 5 each | 12.0% | 7.0% |
| near a logarithm | 60 at the noisy end | 12.4% | 2.5% |
| near a logarithm | 60 at the quiet end | 9.9% | 3.6% |

Kepler b529e36b17d5f7e7f92d10872011c91af757bc56 (uncommitted changes: False), Python 3.12.3, 1754 s.
