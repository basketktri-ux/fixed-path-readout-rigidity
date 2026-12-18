# Fixed path readout at multiple interference phases

**Exact phase counts and three-phase rigidity** · Yusuf Kaan Öğüt · Research preprint, December 2026

[Read the paper](paper/Fixed-Path-Readout-Rigidity.pdf) · [LaTeX source](paper/main.tex) · [Reproduce the results](verification/README.md) · [Companion paper](https://github.com/basketktri-ux/cross-probability-links/tree/v1.0.0)

A source can change the phase of an interference fringe without changing the probability of either path. Suppose the person guessing the path receives the quantum memory but never learns the phase label. How much can they lose by having to use a single measurement?

## A three-level example

The first arm has probability $q=3/4$. A three-level marker passes through a controlled unitary. The source selects one of three phases separated by 120 degrees. Its inputs may be designed for the task, and a common binary measurement must give the final guess. The support and the memory both have dimension three.

| Magnitude of the off-diagonal entry | Best constant guess | Best common reader | Separate readers |
| ---: | ---: | ---: | ---: |
| 0.40 | 0.75 | 0.760015779687 | 0.80 |
| 0.30 | 0.75 | 0.896744400753 | 0.90 |

For the second row, a measurement attaining 0.90 at all three phases would have to be a projection of rank $9/4$. A projection has integer rank. The exact optimum quantifies what this obstruction costs.

## Where to start

- **Section I** specifies the source, side information and timing. The path probability must be constant on the entire allowed subspace. Agreement at a few selected inputs alone does not suffice.
- **Section II** gives the exact phase count for a prescribed measurement. Only the dimensions of its zero and one eigenspaces enter. The proof credits the Weyl–Horn theorem and geometric mean decomposition for the matrix construction.
- **Sections III and IV** treat two phases, general finite lists and the three equally spaced phases. For the last problem the optimum of the worst score equals the optimum of the uniform mean. The proof covers $1/2\leq q<g<1$ after relabelling the paths. Appendices A and B give the determinant argument and the computer-assisted inequalities.
- **Sections V and VI** describe local rigidity on the strict cyclic branch for unequal priors, and a statistical test under stated calibration and trust assumptions.

The [verification guide](verification/README.md) separates the scalar inequalities used by the proof from numerical attempts to improve the score. The latter include 640 local optimization starts. All inputs are mathematical examples or simulations. There are no measured data.

## Why there are two papers

[Cross-Probability Links](https://github.com/basketktri-ux/cross-probability-links/blob/v1.0.0/paper/Cross-Probability-Links.pdf) asks whether the same apparatus can carry an objective probability even when the rest of its quantum state is open to different assignments. Both papers use the table above. The optimization here requires no interpretation of quantum probability.

## Build and cite

A TeX Live installation with REVTeX 4.2, the APS bibliography style and TikZ can build the PDF. The figures are embedded in the source.

```sh
cd paper
pdflatex -halt-on-error main.tex
bibtex main
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
```

The generated [bibliography](paper/main.bbl) is also included. For the unchanged source, running pdfLaTeX three times with the supplied bibliography is sufficient. The local output is `main.pdf`.

Use the [citation metadata](CITATION.cff) or cite Yusuf Kaan Öğüt, *Fixed path readout at multiple interference phases: Exact phase counts and three-phase rigidity*, research preprint, version 1 (2026). [Versioned files](https://github.com/basketktri-ux/fixed-path-readout-rigidity/tree/v1.0.0).

This manuscript develops an earlier combined draft. It has not undergone independent peer review. The author proposed the motivating question and directed the project. OpenAI Codex contributed substantially to the derivations, literature search, checks, code and English drafting. Independent scrutiny of the analytic reductions and the interval calculations is welcome.

## Türkçe özet

Bir parçacığın ilk yoldan geçme olasılığı her hazırlamada 3/4 kalsın. Fazı bilen bir okuyucu, belleğe bakarak yolu yüzde 80 başarıyla tahmin edebiliyor. Üç eşit aralıklı fazda aynı ölçümü kullanmak zorunda kalırsa, bu örnekte en iyi garanti yaklaşık yüzde 76,0016. Makale bu kaybın hangi koşullarda ortaya çıktığını ve en iyi ölçümün ne zaman tek biçimde belirlendiğini inceliyor.
