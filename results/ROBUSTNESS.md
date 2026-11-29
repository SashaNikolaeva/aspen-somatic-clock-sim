# Robustness checks (diploid, 10% counting error unless stated)

200 simulated datasets per row. Cells = share of datasets with p < 0.05.
Division column: power when division is real; false positive when truth = time.
Heat column: false positive when truth = division.

| scenario | count error | ramets | truth | naive div | naive heat | eiv div | eiv heat | eiv_side div | eiv_side heat |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 0.00 | 24 | division | 1.00 | 0.04 | 1.00 | 0.04 | 1.00 | 0.04 |
| baseline | 0.00 | 24 | time | 0.04 | 1.00 | 0.04 | 1.00 | 0.04 | 1.00 |
| baseline | 0.05 | 24 | division | 1.00 | 0.12 | 1.00 | 0.06 | 1.00 | 0.07 |
| baseline | 0.05 | 24 | time | 0.04 | 1.00 | 0.05 | 1.00 | 0.04 | 1.00 |
| baseline | 0.10 | 12 | division | 0.95 | 0.21 | 0.97 | 0.06 | 0.97 | 0.06 |
| baseline | 0.10 | 12 | mixed | 0.60 | 0.85 | 0.73 | 0.66 | 0.69 | 0.65 |
| baseline | 0.10 | 12 | time | 0.09 | 0.98 | 0.10 | 0.97 | 0.09 | 0.96 |
| baseline | 0.10 | 24 | division | 1.00 | 0.35 | 1.00 | 0.09 | 1.00 | 0.07 |
| baseline | 0.10 | 24 | mixed | 0.85 | 0.98 | 0.88 | 0.86 | 0.87 | 0.83 |
| baseline | 0.10 | 24 | time | 0.05 | 1.00 | 0.09 | 1.00 | 0.07 | 1.00 |
| baseline | 0.20 | 24 | division | 0.97 | 0.96 | 0.99 | 0.50 | 0.99 | 0.40 |
| baseline | 0.20 | 24 | time | 0.01 | 1.00 | 0.13 | 1.00 | 0.12 | 1.00 |
| realistic | 0.10 | 12 | division | 0.99 | 0.19 | 0.99 | 0.07 | 0.99 | 0.09 |
| realistic | 0.10 | 12 | mixed | 0.85 | 0.79 | 0.88 | 0.49 | 0.69 | 0.58 |
| realistic | 0.10 | 12 | time | 0.33 | 1.00 | 0.42 | 0.88 | 0.07 | 0.98 |
| realistic | 0.10 | 24 | division | 1.00 | 0.28 | 1.00 | 0.07 | 1.00 | 0.09 |
| realistic | 0.10 | 24 | mixed | 0.98 | 0.99 | 0.99 | 0.79 | 0.87 | 0.89 |
| realistic | 0.10 | 24 | time | 0.47 | 1.00 | 0.59 | 0.99 | 0.10 | 1.00 |
