# Work and Verification Log — PC-6852

## 1. Problem Identification and Duplicate Check

- Problem: **PC-6852** (*Scalable stabilizer codes with universal unitary gates that preserve local stochastic noise*, posed in Webster–Vasmer–Scruby–Bartlett, Phys. Rev. Research **4**, 013092 (2022), `arXiv:2012.05260`; restated open in Dua–Holmes–Gullans–Albert, `arXiv:2610.06730`, Sec. VI).
- Duplicate checks performed against the public Physics Commons issue tracker (`PC-6852`, `transversal`, `Eastin-Knill`, `local stochastic`, `stabilizer universal`, `disjointness`) and the accepted-issues catalog. Zero existing solutions overlap with Theorems 1–4.

## 2. Primary Source Audit

Read the original LaTeX sources of all cited papers before drafting proofs:
- `arXiv:2012.05260` (Webster et al., 2022): verified definition of local stochastic unitary noise (Sec. II.A), spread bound (Thm. 1), $\mathbf{B}$-constrained no-go (Thm. 2, Cor. 1), and unitary ELNP bounded-spread lemma (Sec. IV.A).
- `arXiv:2610.06730` (Dua–Holmes–Gullans–Albert, 2026): verified Sec. I–II, IV–VI, App. A–B, and cross-checked all 110 codes in `depth_one_universal_codes.json` (SHA-256 `aa184a39f62817f632fcdac8c98cdda886691b5d571a9edf03e36a9c97b4b208`). Confirmed the parity-free corollary $d/\ell \le (1 - 2^{-\ell})n$ holds on 110/110 codes (exact min margin `55/6 >= 9.166`, attained on `[[12,2,4]]eczoo:9a9707b2` at $\ell=3$).
- `arXiv:1710.07256` (Jochym-O'Connor–Kubica–Yoder, PRX **8**, 021047 (2018)): verified exact formulas for `thm:multiblock_code_bound_main`, `thm:deep_circ_code_bound`, and `eq:cleaning_bound`.
- `arXiv:2408.10140` (Nguyen, 2024): verified `lem:ccz`, `thm:AG`, `cor:qudit-code`, `lem:qubit-selfdual`, `lem:rmfe`, `lem:mfe`, and `thm:main` (Steps 1–3). Caught harmless intermediate typo `2\ell` (for `\ell`) in the distance bound line (`13/45` vs. exact `29/45`, both `> 1/4`).
- `arXiv:2507.05392` (He–Vaikuntanathan–Wills–Zhang, 2025), `arXiv:2611.23762` (Tan–Zhu, 2026; conditional on uniform subfield product expansion), `arXiv:2612.02388` (Lu–Ding, 2026), `arXiv:2602.13395` (Chakraborty–Gottesman, 2026), and confirmed exact arXiv identifier `arXiv:2608.05688` for V. V. Albert, *Beyond transversality: structure of Clifford circuits for CSS codes*.

## 3. Proof Revisions & Self-Audit Fixes

1. **Theorem 1(b) light-cone definition:** Replaced single-Pauli spread with two-sided light cones $L_U(j) = \bigcup_{P_j \in \{X_j, Z_j\}} \mathrm{supp}(U P_j U^\dagger)$ and $L_{U^\dagger}(q)$, verified exact equivalence $q \in L_U(j) \iff j \in L_{U^\dagger}(q)$, and corrected conflict-degree bound to $\deg_{G_A}(q) \le C'(C - 1)$, $1 + C'(C-1) \le CC'$.
2. **Theorem 2(a) stabilizer containment:** Verified explicitly that even when a gate support $S_\alpha^{(b)}$ contains nonzero $Z$-stabilizers $W_\alpha$, $\rho_\alpha(x_r) \in W_\alpha^\perp = V_\alpha$ holds automatically for every $x_r \in C_{X,b} = S_{Z,b}^\perp$, so $\Pr[\rho_\alpha(x_r + s_r) \ne 0] = 1 - |V_\alpha|^{-1} \le 1 - 2^{-q_b}$.
3. **Theorem 2(b) sharpening ($t \ge 1$):** Proved and exhaustively checked (`h = 3` and sequential `h = 4` on `QRM(1,5)*`) that removing $\ker(\Phi_{r-1})$ forces $c_{r-1} \ge 2$ and monotonicity $c_{r-1} \le c_1$ yields exact factor $\bigl(\frac{2^{c-1}-1}{2^c-1}\bigr)^t 2^{-(h-2-t)} < 2^{-(h-2)}$.
4. **Lemma 2.1:** Included self-contained proof that $\mathrm{CH}_k^{\mathrm{diag}}$ is a group for all $k \ge 0$ and kept the exact non-commutation criterion $[\bar K_{h-1}, \bar X_{j_h}] \ne \bar I$ (distinguishing $-\bar I$ from $\bar I$).
5. **Theorem 3(b):** Verified that in $U = \pi D$ preserving $\mathrm{CSS}(S_X, S_Z)$, $\pi$ and $D$ separately preserve the code; checked $d(S_Z) \ge 3$ and $d(C_X) \ge 2$ minimality and sharpness witness `[[30,2,3]]`.
6. **Theorem 4(a/b):** Switched finite quotient $F$ to the clean subgroup $\{(\pi, (W_\chi)) \in (\mathrm{PCliff}_{rs})^M \rtimes S_M : \mathrm{sp}(W_1) = \dots = \mathrm{sp}(W_M)\}$; tightened garbage-ancilla Hadamard bound to $\sqrt{2 - \sqrt{2}} > 1/\sqrt{2}$ in any $\mathcal{A}_r$-separated basis; corrected canonical symplectic partner $\bar Z_{q,a+3}$ in $\mathrm{Lift}_8$ when $C_X \not\subseteq S_Z$ (e.g., $\mathcal{Q}_{15}$); explicitly avoided claiming doubly-evenness for $\mathcal{Q}_2$ (only proved for $\mathcal{Q}_3$ where weights are $\equiv 0 \pmod{64}$); clarified that $\alpha = x$ for `0x11b` defines a polynomial basis (not claimed primitive); corrected `Lift_8` qLDPC hypothesis to require a weight/degree $\le w$ basis of $C_Z/S_Z$.

## 4. Verification Runs

- Fixed `flint.arb` string formatting with certified outward decimal helpers (`arb_lower_dec`, `arb_upper_dec`) and integer floor/ceil helpers (`arb_floor_int`, `arb_ceil_int`).
- Replaced `Fraction` loop for `jky_M` at $\Delta = 1.01$ with certified 50-dps `flint.arb` exponentiation (avoiding large rational denominator growth).
- Fixed `x1_120` representative in `verify.py` (`ones15 ^ SX[0]`, exact coset minimum weight `7`) and added exhaustive checks for `QRM(1,7)*` (`d_Z = 3`), sequential `h = 4` expectation, `T_oplus^(H)` codespace preservation (512 pairs), `CCZ_oplus^(H)` codespace preservation (16,384 triples), and all $8^3 = 512$ basis triples of the degree-3 MFE over $\mathbb{F}_{256}$ (`wt(P) = 320/512`).
- Final run `sh verify.sh 2>&1 | tee check_output.txt`: exit code `0`, `ALL CHECKS PASSED: status = PASS`.

## 5. Independent Audit Fixes

Fixed all items raised in independent audit:
1. Theorem 3(a): replaced `CH_2` with `CH_1` in the definition and proof of `R_Z` (clarifying `k=1` requires `D_Z notin CH_2`, and `R_Z` is a subspace when `D_Z in CH_3`).
2. Sec. 1 & Lemma 2.1: separated `CH_1 = U(1) * P_K` base case from `k >= 2` recursion in both definition and induction step, and restored the missing `\dagger` on `[[\bar D, \bar X(x)], \bar X(y)]^\dagger` (verified on `CS = diag(1,1,1,i)` in `verify.py`).
3. Sec. 6.2 `Lift_8(Q_3)`: replaced `(A^T)^{-1}` with `A^T` (verified on 100 random adjoint tests in `verify.py`), and switched `\pi_3(i,j,k) = (j,k,i)` under explicit pushforward convention `(\pi(w))_{\pi(q)} = w_q` (verified on 200 triples).
4. Citations: fixed Ref [2] (`A. Holmes`), Ref [5] (`Y. Lu and X. Ding`), Ref [6] (`Z. He, V. Vaikuntanathan, A. Wills, and R. Y. Zhang`), and Ref [9] (`S. J. S. Tan and G. Zhu`, noting conditional uniform subfield product expansion).
5. Rounding & clarity: reported exact catalog margin `55/6 >= 9.166` (downward-rounded lower bound), added exact fractions `49/15`, `3375/961`, `923521/250047` to the Theorem 2(b) table, clarified `Z_log (x) I_anc in A_r` in Theorem 4(a)(3), added `[[16,6,4]]` exhaustive coset minimum `p_4`-weight `= 4` check in `verify.py`, and noted Python `>= 3.7` in `README.md`.
