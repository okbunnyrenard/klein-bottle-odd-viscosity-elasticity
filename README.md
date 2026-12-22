# Can One Hear a Klein Bottle? Stiefel–Whitney Obstruction, Boundaryless Chiral Waveguides, Sub-EP Odd Elasticity, and Chiral Acoustic Horizons

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25508509.svg)](https://doi.org/10.5281/zenodo.25508509)

**Research draft (18 pages, December 2026) — Open for expert scrutiny**

- **Archived preprint (Zenodo DOI):** [`10.5281/zenodo.25508510`](https://doi.org/10.5281/zenodo.25508510) (all versions: [`10.5281/zenodo.25508509`](https://doi.org/10.5281/zenodo.25508509))
- **Manuscript (PDF):** [`klein_odd_viscosity.pdf`](klein_odd_viscosity.pdf)
- **LaTeX source:** [`klein_odd_viscosity.tex`](klein_odd_viscosity.tex) (requires [`notes.sty`](notes.sty) and [`figures/`](figures/))
- **Verification & figure-generation script:** [`klein_odd_viscosity.py`](klein_odd_viscosity.py)
- **Audited numerical archive (strict RFC-8259 JSON):** [`klein_odd_viscosity_results.json`](klein_odd_viscosity_results.json)

> **Status & Provenance (AI Use Disclosure):** This research draft was developed with AI assistance for symbolic verification, numerical code construction, primary-literature verification, and exposition. **It has not yet undergone human peer review.** Feedback, counterexamples, missing-literature pointers, and collaboration inquiries are warmly welcome.

---

## Summary of Results

Consider two-dimensional active chiral fluids, non-reciprocal odd-elastic solids, and transonic acoustic flows defined directly on the **real-space** flat Klein bottle $\mathbb{K}^2 = \mathbb{R}^2/\Gamma_K$ (with non-trivial first Stiefel–Whitney class $`w_1(\mathbb{K}^2) \neq 0`$ and empty boundary $\partial\mathbb{K}^2 = \emptyset$), compared head-to-head against equal-area locally flat tori $\mathbb{T}^2$ ($`w_1(\mathbb{T}^2) = 0`$).

### Main Theorems & Quantitative Findings

**1. Stiefel–Whitney Obstruction, Unpaired Chiral Seams, and Möbius $\pi$-Flux Splitting (Theorem 1):** Pseudoscalar transport moduli—odd viscosity $`\nu_o`$, Coriolis parameter $f$, and odd shear modulus $K^o$—transform as sections of the orientation line bundle $`\mathcal{O}_\Sigma`$. On any closed non-orientable surface ($`w_1(\Sigma) \neq 0`$), no nowhere-vanishing smooth section can exist, and every transverse profile must change sign along a non-trivial $\mathbb{Z}_2$ $1$-cycle $`\Gamma \sim \mathrm{PD}(w_1(\Sigma))`$. Meanwhile, the covariant stress divergence $`\partial_j\sigma_{ij}^{\mathrm{odd}}`$ preserves exact Hermiticity ($`\mathcal{H}^\dagger = \mathcal{H}`$, zero dissipation) for arbitrary smooth $`\nu_o(x)`$ while generating the diagonal gradient drift $`-k_y \nu_o'(x) I_2`$:

```math
\mathcal{H}(k_y) = \begin{pmatrix} 0 & -i c_s \partial_x & c_s k_y \\ -i c_s \partial_x & -k_y \nu_o'(x) & i[f(x) + L] \\ c_s k_y & -i[f(x) + L] & -k_y \nu_o'(x) \end{pmatrix}, \qquad L \equiv \partial_x(\nu_o \partial_x) - k_y^2 \nu_o.
```

On equal-area $12 \times 12$ drums ($`c_s = 1`$, $`f_0 = 3.0`$, $`|\nu_0| = 0.08`$, glide commutator error `0.00e+00`), uniform $\mathbb{T}^2$ has **`0`** modes in the pure chiral gap window $\omega \in (0.35, 2.48)$, single-seam vertical $`\mathbb{K}^2_V`$ hosts **`12`** converged unidirectional modes (`100%` $`v_g > 0`$, net chirality **`+12`**, $`\mathrm{tail\_frac} \le 4.32 \times 10^{-9}`$; `4` singular $`\nu_o = 0`$ critical-layer artifacts transparently separated), and twin-seam $`\mathbb{T}^2_{\mathrm{2\text{-}seam}}`$ hosts **`24`** paired modes (`+12 / -12`, net `0`, exact 2:1 ratio; `32` artifacts separated). Flipping the relative sign of $`f_0 \nu_0`$ realizes anomalous bulk–edge correspondence ($`|\Delta C_+| = 4`$ vs. $`0`$), while horizontal one-sided Möbius seams $`\mathbb{K}^2_H`$ ($`\mathcal{R}_y`$ commutator `3.06e-15`) split integer Kelvin harmonics ($`k_x = 2\pi n/L_x`$, $\sigma = +1$, `4` modes) from half-integer $\pi$-flux Yanai harmonics ($`k_x = 2\pi(n + 1/2)/L_x`$, $\sigma = -1$, `5` modes).

**2. 2D Pseudospectral RK4 Barrier Scattering (Section 4):** Propagating a mid-gap Kelvin wave packet against a `75%` sound-speed barrier on $`\mathbb{K}^2_V`$ ($96 \times 72$ double-cover grid, $h = 0.25$, $740$ RK4 steps to $t = 11.1$) yields transmission $`T = 99.62\%`$ and residual backscatter $`R = 0.38\%`$ (backward Poynting flux `0.715%`, energy drift `4.29e-9`, glide equivariance error `5.88e-15`), versus $`T = 55.86\%`$ and $`R = 43.56\%`$ (energy drift `2.09e-8`) in a matched non-chiral refractive waveguide control ($`c_{\mathrm{clad}} = 1.45`$)—a **`115.3x`** suppression of backscattered energy (`27.0x` in backward Poynting flux).

**3. Three-Phase Non-Reciprocal Odd Elasticity & Forced EP Double-Walls (Theorem 2):** On $\mathbb{K}^2$ with $`K^o(x) = K^o_0 \cos(\pi x / L_x)`$ ($B = 2.0$, $\mu = 1.0$, uniform bulk $`\mathrm{EP}_2`$ at $B/2 = 1.0$, exact damped Hopf threshold $`K^o_{\mathrm{Hopf}}(k=1,\gamma=0.4) = 1.148913`$), the elastodynamic spectrum displays: (i) a passive sanctuary ($`0 \le K^o_0 < 0.20538`$); (ii) an undamped ($\gamma = 0$), fundamental $m = 1$ sub-EP seam-gradient $PT$-breaking instability starting at $`K^o_{\mathrm{seam}} = 0.20538`$ (`4.87x` below $B/2$; explicitly qualified: damping $\gamma = 0.40$ suppresses onset to `1.0147`, and an artificially modulated twin-seam $\mathbb{T}^2$ shares the local gradient coupling while $`w_1(\mathbb{K}^2) \neq 0`$ makes $`(K^o)' \neq 0`$ topologically unavoidable); and (iii) super-EP active bulk engines ($`K^o_0 > B/2`$) bounded by mandatory real-space **EP double-walls**

```math
x_{\mathrm{EP}}^{\pm}(K^o_0) = \frac{L_x}{2} \pm \frac{L_x}{\pi}\arcsin\!\left(\frac{B}{2 K^o_0}\right),
```

which expel **`94.48%`** of unstable active-mode energy outside the topologically protected passive seam corridor at $`K^o_0 = 1.65`$.

**4. Tabletop Chiral Acoustic Horizon Audit (Theorem 3):** Boosting the covariant $3 \times 3$ odd-viscous operator with transonic flow $`\mathbf{u}_0 = (-v_0(x), 0)`$ yields the exact cubic dispersion ($`W = \omega + v_0 k_x`$, $`\delta = k_y \nu_o'(x_H)`$, $`\Omega_k = f(x_H) - \nu_o(x_H) k^2`$):

```math
W\big[(W + \delta)^2 - \Omega_k^2\big] - c_s^2 k^2 (W + \delta) = 0,
```

with Hellmann–Feynman acoustic equipartition slope $-1/2$ at low $k$. Evaluated self-consistently on the smooth Klein chiral flank $`x_H = L_x/4`$ ($`\nu_o = 0.14142`$, $`\nu_o' = -0.03702`$): (i) 1D normal incidence ($`k_y = 0`$) has identically zero parity asymmetry (`0.0`) and superluminal UV cutoff $`\omega_{\max} = 1.2057`$ (Unruh limit err `8.55e-15`); (ii) high-obliquity windows ($`k_y = \pm 1.50`$) close completely and no propagating acoustic ergoregion exists (flank gradient is `1.22%` of the required $`3.0370 c_s`$ threshold); and (iii) inside the open oblique window $`k_y = \pm 0.40`$, 160-node Gauss–Legendre upper-half-plane Cauchy-contour WKB quadrature (Coutant–Parentani–Finazzi 2012, App. C; path independence `1.07e-14`) gives a **`1.38x`** (`1.3813`) chiral Hawking flux asymmetry at $\omega = 0.45$ under the local-gradient WKB approximation.

---

## Relation to Prior Literature

- **Momentum-space Brillouin Klein bottles & exceptional points:** **Chen, Yang & Zhao (2022)** (*Nat. Commun.* 13, 2215; `arXiv:2204.12438`), **Tao et al. (2024)** (*Phys. Rev. B* 109, 134107; `arXiv:2305.09174`), and **Zhu et al. (2024)** (*Sci. Bull.* 69, 2050–2058; `arXiv:2305.08450`) realize Klein-bottle and 3D Klein-space topology in **momentum space** via $\mathbb{Z}_2$ artificial gauge fields on orientable crystal lattices. **Wang, Zhang, Zhang, Tong & Qiu (2026)** (*Nat. Commun.* 17, 9638; `arXiv:2601.02442`) demonstrate anomalous non-annihilating EP collisions on a momentum-space Brillouin Klein bottle in a two-band acoustic lattice. By contrast, our work studies **real-space** flat Klein-bottle domains $\mathbb{K}^2$ ($`w_1(\mathbb{K}^2) \neq 0`$) for continuous odd-viscous and odd-elastic PDEs, where the obstruction acts on real-space pseudoscalar moduli, generating boundaryless unpaired waveguides, Möbius $\pi$-flux Yanai quantization, real-space EP double-walls, and flank-gradient acoustic horizons.
- **Spectral geometry & odd continuum mechanics:** Kac (1966), Gordon–Webb–Wolpert (1992), Avron (1998), Delplace–Marston–Venaille (2017), Souslov et al. (2019), Tauber–Delplace–Venaille (2019, 2020), Scheibner et al. (2020), Fruchart–Hanai–Littlewood–Vitelli (2021), and Fruchart–Scheibner–Vitelli (2023).
- **Dispersive analog gravity:** Unruh (1981), Corley–Jacobson (1996, `arXiv:hep-th/9601073`), and Coutant–Parentani–Finazzi (2012, `arXiv:1108.1821` Appendix C).

---

## Reproducing the Numerical Suite & PDF

### 1. Run the Verification & Figure-Generation Script
Requires Python 3.9+, `numpy`, `scipy`, and `matplotlib` (~60 seconds):

```bash
python -W default klein_odd_viscosity.py
```

This runs all four numerical modules, verifies all built-in assertions, writes strict RFC-8259 JSON to `klein_odd_viscosity_results.json`, and regenerates the three vector PDF and 300-DPI PNG figures in `figures/`.

### 2. Recompile the Manuscript PDF
With `tectonic` (or `pdflatex` / `lualatex`):

```bash
tectonic -X compile klein_odd_viscosity.tex
# or:
pdflatex klein_odd_viscosity.tex && pdflatex klein_odd_viscosity.tex
```

---

## Priority Screen Note

A literature screen through December 2026 (including primary-source checks of Brillouin Klein-bottle insulators and exceptional points in Chen–Yang–Zhao 2022, Tao et al. 2024, Zhu et al. 2024, and Wang et al. 2026, alongside odd-viscosity, odd-elasticity, anomalous bulk–edge correspondence, and dispersive analog-gravity references) found no prior work establishing the real-space Stiefel–Whitney obstruction on $\mathbb{K}^2$ for covariant odd-viscous waveguides, sub-EP odd-elastic double-walls, and exact $3 \times 3$ cubic oblique acoustic horizons. This is a limited negative search result and does not certify priority; pointers to any earlier work are very welcome.

---

## License

- **Manuscript, LaTeX source, PDF, figures, data archive, and documentation** (`klein_odd_viscosity.tex`, `klein_odd_viscosity.pdf`, `notes.sty`, `figures/`, `klein_odd_viscosity_results.json`, `README.md`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Code** (`klein_odd_viscosity.py`): MIT License

See [`LICENSE`](LICENSE) for full terms.
