# Verification guide

All paths below start at the **repository root**. The checks run locally, without network access. The reference environment used CPython 3.12.16, NumPy 2.5.5 and SciPy 1.18.1. Only the optional numerical scripts use external Python packages.

## 1. Reproduce the scalar certificates

```sh
python3 verification/run.py
```

This runs the four interval programs, two rational checks of the examples and one numerical calibration check. A failing check stops the run. To isolate a particular result, run its file on its own, for example `python3 verification/high.py`.

The boxes below cover the parameter regions specified in Appendix B. Each entry gives **certified / excluded** counts. Excluded boxes lie outside the required region. The different subdivisions are deliberate.

| Comparison | Integer intervals | Fraction intervals |
| --- | ---: | ---: |
| Rank two, 0.5 to 0.9 | 880 / 25 | 433 / 13 |
| Path exchange, 0.35 to 0.5 | 51 / 28 | 11 / 4 |
| High prior, u ≤ p | 45 / 0 | 280 / 0 |
| High prior, u ≥ p | 750 / 92 | 3159 / 178 |
| Rank one, direct | 457 / 57 | 448 / 58 |
| Rank one, interpolation | 17 / 12 | 10 / 4 |

- [bounds.py](bounds.py) and [high.py](high.py) use integer endpoints in units of $10^{-16}$. They enclose multiplication, reciprocals and square roots outwards.
- [exact_check.py](exact_check.py) and [recheck_high.py](recheck_high.py) use rational arithmetic and dyadic enclosures of square roots. The latter uses floating point only to order the trial multipliers. Every acceptance test uses rational bounds.
- The scalar comparisons enter the three-phase proof. A reader auditing the proof should also check the reduction to two real parameters, the admissible charts, and the determinant and trace estimates in the paper. Both implementations rely on those mathematical reductions.
- [values.py](values.py) brackets the two cyclic scores and checks an example that invalidates a stronger unrestricted inequality. [trine_determinant.py](trine_determinant.py) checks the separate Appendix C witness, including the upper bound 0.896885664.
- [calibration.py](calibration.py) checks the four-basis reconstruction and the finite-sample illustration in floating point. The first design uses at most 80,400 calibration trials and 41,608 verification trials. The second changes the verification rule. These are design calculations under explicit assumptions.

## 2. Run all matrix and statistical examples

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r verification/requirements.txt
.venv/bin/python verification/run.py --all
```

If using a different supported Python environment, install compatible NumPy and SciPy versions. Numerical residuals can vary with the linear algebra library.

| File | What to compare |
| --- | --- |
| [phase_checks.py](phase_checks.py) | Constructions for 220 free-reader and 354 prescribed-effect cases, including empty capacities |
| [readout_checks.py](readout_checks.py) | Two phases, irregular lists and the scope of path calibration |
| [operational_checks.py](operational_checks.py) | Direct bipartite scores, input control, imperfect calibration and verifier probabilities |
| [stability_checks.py](stability_checks.py) | Perturbations showing the square-root exponent cannot be improved |
| [moments.py](moments.py) | The two shifted moment expansions in Appendix A on 4,000 matrices |
| [check_results.py](check_results.py) | Rescoring the ten retained designs and 500 unshifted moment checks |

## 3. Repeat the optimization

```sh
.venv/bin/python verification/run.py --search
```

This includes the earlier steps and repeats 64 starts at each of ten parameter pairs. [search_trine.py](search_trine.py) works in the eigenbasis of the unknown unitary. It solves the target equations for the input magnitudes and optimizes the mean decision score. The objective does not evaluate the analytic cyclic formula. Sixteen starts per pair use symmetry in their initialization. The calculation is a local search and cannot establish a global upper bound.

The runner uses a temporary file and leaves [search_results.json](search_results.json) unchanged. To retain a new run or inspect just this step, use

```sh
.venv/bin/python verification/search_trine.py > new-search.json
.venv/bin/python verification/check_results.py new-search.json
```

The JSON stores the best design per pair, including its seed, nine real coordinates, target residual, projector rank, mean and worst score for that same reader. The comparison tolerance for the two scores is $10^{-7}$. The retained inputs and measurement matrices may vary between runs related by symmetry.

For the physical interpretation of the shared examples, see the [companion manuscript](https://github.com/basketktri-ux/cross-probability-links/tree/v1.0.0).
