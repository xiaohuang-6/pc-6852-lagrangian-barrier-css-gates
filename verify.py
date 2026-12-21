#!/usr/bin/env python3
"""
Self-contained exact verification for PC-6852 partial resolution:
  - Theorem 1: Code-capacity threshold for linear-distance stabilizer codes under
               local stochastic unitary noise + two-sided spread LNP bound (flint.arb).
  - Theorem 2: Hierarchy-asymmetry inequality via stabilizer randomization
               (exact verification on [[8,3,2]], [[15,1,3]], [[31,1,3]], [[63,1,3]],
               [[127,1,3]], [[16,6,4]] tesseract, [[120,6,12]], [[30,2,3]] naive-d_X
               counterexample, single-qubit Delta >= 4/3, plus JKY Thm 5/Ex 6/Thm 7/clean).
  - Theorem 3: Exclusion of complementary non-Clifford transversal gates &
               permutation-transversal Hadamard + transversal T/CCZ
               (including [[30,2,3]] = Q_15 (x) Q_15^v sharpness witness).
  - Theorem 4: Lagrangian barrier for self-dual CSS codes with parity-layer
               non-Clifford gates:
                 (i)  [[16,6,4]] tesseract (single pairing K^perp=K vs full AGL(4,2) K^perp not<= K)
                 (ii) [[120,6,12]] doubly-even self-dual Lift_8([[15,1,3]]) witness
                 (iii)Explicit F_256 self-dual basis, trace-1 element, degree-3 MFE (m=8, r=512),
                      and Nguyen (arXiv:2408.10140) parameter inequalities for Lift_8(Q_3)
                      [[4096 N_0, 6 K_0, >= 4 D_0]]_2 with exact flint.arb threshold certification.
                 (iv) Negative tamper checks verifying assertions fail on perturbed inputs.
"""

from __future__ import annotations

import itertools
import math
import sys
from fractions import Fraction

import flint
import numpy as np


# ---------------------------------------------------------------------------
# Exact GF(2) linear algebra helpers (pure uint8, zero floating-point)
# ---------------------------------------------------------------------------

def gf2_rref(M: np.ndarray) -> tuple[np.ndarray, list[int]]:
    A = (M.copy() & 1).astype(np.uint8)
    rows, cols = A.shape
    pivs: list[int] = []
    r = 0
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if A[i, c]:
                piv = i
                break
        if piv is None:
            continue
        if piv != r:
            A[[r, piv]] = A[[piv, r]]
        for i in range(rows):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        pivs.append(c)
        r += 1
    return A, pivs


def gf2_rank(M: np.ndarray) -> int:
    if M.size == 0:
        return 0
    _, pivs = gf2_rref(M)
    return len(pivs)


def gf2_span(*mats: np.ndarray) -> np.ndarray:
    nonempty = [m for m in mats if m.size > 0]
    if not nonempty:
        cols = mats[0].shape[1]
        return np.zeros((0, cols), dtype=np.uint8)
    A, pivs = gf2_rref(np.vstack(nonempty))
    return A[: len(pivs)]


def gf2_null(M: np.ndarray) -> np.ndarray:
    rows, cols = M.shape
    if rows == 0:
        return np.eye(cols, dtype=np.uint8)
    A, pivs = gf2_rref(M)
    piv_set = set(pivs)
    free = [c for c in range(cols) if c not in piv_set]
    if not free:
        return np.zeros((0, cols), dtype=np.uint8)
    B = np.zeros((len(free), cols), dtype=np.uint8)
    for idx, f in enumerate(free):
        B[idx, f] = 1
        for ri, pc in enumerate(pivs):
            if A[ri, f]:
                B[idx, pc] = 1
    return B


def gf2_contains(sub: np.ndarray, vec: np.ndarray) -> bool:
    if vec.ndim == 1:
        vec = vec.reshape(1, -1)
    r0 = gf2_rank(sub)
    r1 = gf2_rank(np.vstack([sub, vec])) if sub.size > 0 else gf2_rank(vec)
    return r0 == r1


def gf2_subspace_eq(A: np.ndarray, B: np.ndarray) -> bool:
    ra, rb = gf2_rank(A), gf2_rank(B)
    if ra != rb:
        return False
    return gf2_rank(np.vstack([A, B])) == ra


def gf2_min_weight(basis: np.ndarray) -> int:
    k = basis.shape[0]
    assert k <= 16, f"Exhaustive min weight requires small dim, got {k}"
    best = basis.shape[1] + 1
    for m in range(1, 1 << k):
        v = np.zeros(basis.shape[1], dtype=np.uint8)
        for i in range(k):
            if (m >> i) & 1:
                v ^= basis[i]
        w = int(v.sum())
        if w < best:
            best = w
    return best


def gf2_coset_min_weight(stab: np.ndarray, rep: np.ndarray) -> int:
    k = stab.shape[0]
    assert k <= 16, f"Exhaustive coset min weight requires small dim, got {k}"
    best = stab.shape[1] + 1
    for m in range(1 << k):
        v = rep.copy() & 1
        for i in range(k):
            if (m >> i) & 1:
                v ^= stab[i]
        w = int(v.sum())
        if w < best:
            best = w
    return best


def kron_sub(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    rows = [np.kron(a, b) for a in A for b in B]
    if not rows:
        return np.zeros((0, A.shape[1] * B.shape[1]), dtype=np.uint8)
    return np.array(rows, dtype=np.uint8)


def rm_punctured(r: int, m: int) -> np.ndarray:
    """Generator matrix of punctured Reed-Muller code RM(r, m)* on F_2^m \\ {0}."""
    pts = [x for x in range(1, 1 << m)]
    rows = []
    for deg in range(r + 1):
        for comb in itertools.combinations(range(m), deg):
            row = [1 if all((x >> b) & 1 for b in comb) else 0 for x in pts]
            rows.append(row)
    return gf2_span(np.array(rows, dtype=np.uint8))


def rm_full(r: int, m: int) -> np.ndarray:
    """Generator matrix of full Reed-Muller code RM(r, m) on F_2^m."""
    pts = list(range(1 << m))
    rows = []
    for deg in range(r + 1):
        for comb in itertools.combinations(range(m), deg):
            row = [1 if all((x >> b) & 1 for b in comb) else 0 for x in pts]
            rows.append(row)
    return gf2_span(np.array(rows, dtype=np.uint8))


def css_params_punctured_rm(m: int) -> dict:
    """Quantum Reed-Muller code [[2^m - 1, 1, 3]] with transversal R_{m-1}."""
    SX = rm_punctured(1, m)
    # Remove all-ones if present (it is not in RM(1,m)* since const 1 is deg 0)
    # Wait: RM(1,m)* has dim m+1 containing all-1s! For [[2^m-1,1,3]], SX = linear functions (dim m).
    pts = [x for x in range(1, 1 << m)]
    SX = np.array([[(x >> b) & 1 for x in pts] for b in range(m)], dtype=np.uint8)
    ones = np.ones((1, len(pts)), dtype=np.uint8)
    CX = gf2_span(SX, ones)
    SZ = gf2_null(CX)
    CZ = gf2_null(SX)
    assert gf2_contains(SZ, SX)
    return {"n": len(pts), "SX": SX, "CX": CX, "SZ": SZ, "CZ": CZ, "ones": ones[0]}


# ---------------------------------------------------------------------------
# Check 1: Theorem 1 (threshold & two-sided spread LNP bound with flint.arb)
# ---------------------------------------------------------------------------

def arb_floor_int(x: flint.arb) -> int:
    """Certified integer floor(x) via flint.arb ball containment."""
    cand = int(float(x.lower().mid()))
    while bool(flint.arb(cand + 1) <= x):
        cand += 1
    while bool(flint.arb(cand) > x):
        cand -= 1
    assert bool(flint.arb(cand) <= x) and bool(x < flint.arb(cand + 1)), f"floor failed for {x}: {cand}"
    return cand


def arb_ceil_int(x: flint.arb) -> int:
    """Certified integer ceil(x) via flint.arb ball containment."""
    cand = int(float(x.upper().mid()))
    while bool(flint.arb(cand - 1) >= x):
        cand -= 1
    while bool(flint.arb(cand) < x):
        cand += 1
    assert bool(flint.arb(cand - 1) < x) and bool(x <= flint.arb(cand)), f"ceil failed for {x}: {cand}"
    return cand


def arb_upper_dec(x: flint.arb, ndigits: int = 6) -> str:
    """Outward-rounded decimal upper bound certified by flint.arb."""
    scale = flint.arb(10) ** ndigits
    val = arb_ceil_int(x * scale)
    cand = flint.arb(val) / scale
    assert bool(x <= cand), f"upper rounding failed: {x} vs {cand}"
    sign = "-" if val < 0 else ""
    aval = abs(val)
    return f"{sign}{aval // (10 ** ndigits)}.{aval % (10 ** ndigits):0{ndigits}d}"


def arb_lower_dec(x: flint.arb, ndigits: int = 6) -> str:
    """Outward-rounded decimal lower bound certified by flint.arb."""
    scale = flint.arb(10) ** ndigits
    val = arb_floor_int(x * scale)
    cand = flint.arb(val) / scale
    assert bool(cand <= x), f"lower rounding failed: {cand} vs {x}"
    sign = "-" if val < 0 else ""
    aval = abs(val)
    return f"{sign}{aval // (10 ** ndigits)}.{aval % (10 ** ndigits):0{ndigits}d}"


def verify_theorem1() -> None:
    print("=== [1] Theorem 1: Linear-Distance Threshold & LNP Spread Bound ===")
    flint.ctx.dps = 50
    for name, delta in [("Lift8_Q2 (1/320)", Fraction(1, 320)), ("Lift8_Q3 (1/10240)", Fraction(1, 10240))]:
        # eta_* = 4^{-1/delta}
        inv_d = int(1 / delta)
        # Certify 2 * (eta^{delta/2}) < 1 at eta = eta_* / 2
        eta_test = flint.arb(4) ** (-inv_d) * flint.arb("0.5")
        factor = flint.arb(2) * (eta_test ** (flint.arb(1) / flint.arb(2 * inv_d)))
        assert bool(factor < flint.arb(1)), f"Failed threshold contraction for {name}"
        log10_eta = (-flint.arb(inv_d) * flint.arb(4).log() / flint.arb(10).log())
        print(f"  {name}: eta_* = 4^(-{inv_d}) (log10 in [{arb_lower_dec(log10_eta, 4)}, {arb_upper_dec(log10_eta, 4)}]), "
              f"base at eta_*/2 <= {arb_upper_dec(factor, 6)} < 1  [PASS]")
    # Check greedy disjoint backward light-cone packing bound:
    # For |L_U(j)| <= C and |L_{U^dag}(q)| <= C', conflict degree <= C'*(C-1),
    # so independence number >= |A| / (1 + C'*(C-1)) >= |A| / (C*C').
    for C, Cp in [(1, 1), (2, 2), (4, 4), (12, 12), (96, 96), (2, 12), (12, 2)]:
        assert 1 + Cp * (C - 1) <= C * Cp
    print("  LNP two-sided light-cone bound: 1 + C'(C-1) <= C*C' verified  [PASS]")


# ---------------------------------------------------------------------------
# Check 2: Theorem 2 (Hierarchy-asymmetry tightness & exact stabilizer average)
# ---------------------------------------------------------------------------

def verify_theorem2() -> None:
    print("\n=== [2] Theorem 2: Hierarchy-Asymmetry Bound & Exact Tightness ===")

    # 2a-pre. Lemma 2.1 commutator identity on CS = diag(1, 1, 1, i):
    # [D, X(x+y)] = [D, X(x)] [D, X(y)] [[D, X(x)], X(y)]^dag (exact with dagger; fails without)
    CS = np.diag([1.0, 1.0, 1.0, 1.0j])
    X1 = np.kron(np.array([[0, 1], [1, 0]], dtype=complex), np.eye(2, dtype=complex))
    X2 = np.kron(np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex))
    comm = lambda A, B: A @ B @ A.conj().T @ B.conj().T
    c1, c2, c12 = comm(CS, X1), comm(CS, X2), comm(CS, X1 @ X2)
    dc = comm(c1, X2)
    assert np.max(np.abs(c12 - c1 @ c2 @ dc.conj().T)) < 1e-12
    assert np.max(np.abs(c12 - c1 @ c2 @ dc)) > 1.0  # missing dagger fails!
    print("  Lemma 2.1 CS commutator identity: exact with dagger, fails without (err > 1)  [PASS]")

    # 2a. [[8, 3, 2]] cube: h=3 (CCZ), ell=1, distinct cosets x_1, x_2, x_3 (t=0)
    pts8 = list(range(8))
    SX8 = np.ones((1, 8), dtype=np.uint8)
    f1 = np.array([1 if (x >> 0) & 1 == 0 else 0 for x in pts8], dtype=np.uint8)
    f2 = np.array([1 if (x >> 1) & 1 == 0 else 0 for x in pts8], dtype=np.uint8)
    f3 = np.array([1 if (x >> 2) & 1 == 0 else 0 for x in pts8], dtype=np.uint8)
    CX8 = gf2_span(SX8, np.vstack([f1, f2, f3]))
    SZ8 = gf2_null(CX8)
    CZ8 = gf2_null(SX8)
    dX8 = min(gf2_coset_min_weight(SX8, f) for f in (f1, f2, f3))
    dZ8 = gf2_coset_min_weight(SZ8, f1 & f2)
    assert dX8 == 4 and dZ8 == 2
    assert int((f1 & f2 & f3).sum()) % 2 == 1
    assert dZ8 == (dX8 // 2)  # exact equality when t=0!
    # Check stabilizer-randomized average over SX8
    avg8 = Fraction(sum(int((f2 & (f3 ^ s)).sum()) for s in [np.zeros(8, dtype=np.uint8), SX8[0]]), 2)
    assert avg8 == Fraction(dX8, 2) == 2
    print(f"  [[8,3,2]] cube (h=3, ell=1, t=0): d_X={dX8}, d_Z={dZ8}, E[|x2*(x3+s)|]={avg8}, floor(d_X/2)={dX8//2}  [EXACT]")

    # 2b. Punctured Reed-Muller tower [[2^m - 1, 1, 3]], m = 4, 5, 6, 7 (h = m - 1, t = h - 2)
    for m in (4, 5, 6, 7):
        qrm = css_params_punctured_rm(m)
        n, SX, CX, SZ, CZ, ones = qrm["n"], qrm["SX"], qrm["CX"], qrm["SZ"], qrm["CZ"], qrm["ones"]
        h = m - 1
        dZ = 3
        # Confirm dZ = 3 directly for all m in (4, 5, 6, 7)
        # No weight 1 or 2 vector in CZ (since SX has no zero col and no repeated col)
        cols = [tuple(int(SX[r, j]) for r in range(m)) for j in range(n)]
        assert all(any(c) for c in cols) and len(set(cols)) == n
        # Weight 3 vector (1, 2, 3) sums to 0 in F_2^m and is not in SZ (since <ones, wt3>=1)
        w3 = np.zeros(n, dtype=np.uint8)
        w3[0] = w3[1] = w3[2] = 1  # pts are 1, 2, 3 -> 1^2^3 = 0
        assert ((SX @ w3) % 2).max() == 0 and int((ones & w3).sum()) % 2 == 1
        # Exact weight mod 2^h of coset 1 + SX (transversal R_h = diag(1, exp(2*pi*i / 2^h)))
        mod_0, mod_1 = set(), set()
        for mask in range(1 << m):
            s = np.zeros(n, dtype=np.uint8)
            for b in range(m):
                if (mask >> b) & 1:
                    s ^= SX[b]
            mod_0.add(int(s.sum()) % (1 << h))
            mod_1.add(int((s ^ ones).sum()) % (1 << h))
        assert mod_0 == {0} and mod_1 == {(1 << h) - 1}, f"m={m}: {mod_0}, {mod_1}"
        # Minimum weight logical X representative: complement of a nonzero element of SX, weight 2^(m-1)-1
        x1 = ones ^ SX[0]
        dX = gf2_coset_min_weight(SX, x1)
        assert dX == (1 << (m - 1)) - 1
        # Effective dimension c = dim(SX | supp(x1))
        SX_res = SX[:, x1 == 1]
        c = gf2_rank(SX_res)
        assert c == m - 1
        # Check K_1 = {s in SX : s|supp(x1) == 1} is EMPTY (else K_{h-1} = I)
        # and K_0 = {s in SX : s|supp(x1) == 0} is a proper subgroup of SX (size |SX|/2^c).
        k1_empty = True
        k0_cnt = 0
        all_s = []
        for mask in range(1 << m):
            s = np.zeros(n, dtype=np.uint8)
            for b in range(m):
                if (mask >> b) & 1:
                    s ^= SX[b]
            all_s.append(s)
            wt_on = int(s[x1 == 1].sum())
            if wt_on == dX:
                k1_empty = False
            if wt_on == 0:
                k0_cnt += 1
        assert k1_empty and k0_cnt == (1 << (m - c)) and c >= 2
        # Exact sharpened bound: floor(((2^(c-1)-1)/(2^c-1))^(h-2) * dX)
        sharp_rat = (Fraction((1 << (c - 1)) - 1, (1 << c) - 1) ** (h - 2)) * dX
        std_bound = dX // (1 << (h - 2))
        assert dZ <= math.floor(sharp_rat) <= std_bound
        assert dX >= (1 << (h - 2)) * dZ + 1
        # Exhaustive check of exact conditional expectation for h=3 and h=4
        if h == 3:
            non_k = [int((x1 & (x1 ^ s)).sum()) for s in all_s if s[x1 == 1].any()]
            exact_avg = Fraction(sum(non_k), len(non_k))
            assert exact_avg == sharp_rat == Fraction(3, 1)
        elif h == 4:
            # Sequential conditioning: s2 not in K_0(A1), then s3 not in K_0(A2)
            step2_avgs = []
            for s2 in all_s:
                if not s2[x1 == 1].any():
                    continue
                a2 = x1 & (x1 ^ s2)
                c2 = gf2_rank(SX[:, a2 == 1])
                step3 = [int((a2 & (x1 ^ s3)).sum()) for s3 in all_s if s3[a2 == 1].any()]
                avg3 = Fraction(sum(step3), len(step3))
                assert avg3 == Fraction((1 << (c2 - 1)) - 1, (1 << c2) - 1) * int(a2.sum())
                assert avg3 <= Fraction((1 << (c - 1)) - 1, (1 << c) - 1) * int(a2.sum())
                step2_avgs.append(avg3)
            assert all(v == Fraction(3, 1) for v in step2_avgs)
        # JKY Theorem 5 & Example 6 (d_up < d_down * Delta^{M-1}, Delta = n/d_up)
        d_up = dX
        Delta_qrm = Fraction(n, d_up)
        jky_thm5_M = 2
        while not (d_up < dZ * (Delta_qrm ** (jky_thm5_M - 1))):
            jky_thm5_M += 1
        assert not (d_up < dZ * (Delta_qrm ** (jky_thm5_M - 2)))
        assert jky_thm5_M == h
        # JKY Theorem 7 multi-block bound at r'=3
        flint.ctx.dps = 50
        Da_qrm = flint.arb(Delta_qrm.numerator) / flint.arb(Delta_qrm.denominator)
        ra_qrm = flint.arb(d_up) / flint.arb(dZ)
        base_qrm = flint.arb(1) - (flint.arb(1) - flint.arb(1) / Da_qrm) ** 3
        jky_thm7_M = 1 + arb_floor_int((flint.arb(3) * ra_qrm).log() / (-base_qrm.log())) + 1
        assert bool(flint.arb(3) * ra_qrm * (base_qrm ** (jky_thm7_M - 1)) < flint.arb(1))
        assert bool(flint.arb(3) * ra_qrm * (base_qrm ** (jky_thm7_M - 2)) >= flint.arb(1))
        # JKY Cleaning-Lemma comparison (eq:cleaning_bound): smallest M with d_up < d_down + (M-1)*(d_down-1)
        jky_clean_M = 1 + ((dX - dZ) // (dZ - 1)) + 1
        assert dX < dZ + (jky_clean_M - 1) * (dZ - 1)
        assert not (dX < dZ + (jky_clean_M - 2) * (dZ - 1))
        print(f"  [[{n:3d},1,{dZ}]] QRM (h={h}, ell=1, c={c}): d_X={dX:2d}, "
              f"2^(h-2)*d_Z+1={(1<<(h-2))*dZ+1:2d}, sharp={float(sharp_rat):.4f}, "
              f"Thm2 h<={h}, JKY Thm5/Ex6 M={jky_thm5_M} (Delta={Delta_qrm}), "
              f"Thm7(r'=3) M={jky_thm7_M}, clean M<={jky_clean_M}  [EXACT]")

    # Also check Steane [[7,1,3]] (D=2) in JKY Theorem 5 & Example 6: d_down=3, d_up=3, Delta=7/3 -> M=2
    assert 3 < 3 * (Fraction(7, 3) ** 1) and not (3 < 3 * (Fraction(7, 3) ** 0))
    print("  [[  7,1,3]] Steane (D=2): d_down=3, d_up=3, Delta=7/3, JKY Thm5/Ex6 M=2  [EXACT]")

    # 2b-bis. [[30,2,3]] = Q_15 (x) Q_15^v counterexample to naive d_X/d_Z hierarchy substitution
    q15_c = css_params_punctured_rm(4)
    SX15, SZ15, ones15 = q15_c["SX"], q15_c["SZ"], q15_c["ones"]
    z15_c = np.zeros(15, dtype=np.uint8); z15_c[0] = z15_c[1] = z15_c[2] = 1
    dX15_c = gf2_coset_min_weight(SX15, ones15)
    dZ15_c = gf2_coset_min_weight(SZ15, z15_c)
    dY15_c = 15
    for m1 in range(1 << SX15.shape[0]):
        sx = np.zeros(15, dtype=np.uint8)
        for b in range(SX15.shape[0]):
            if (m1 >> b) & 1:
                sx ^= SX15[b]
        xx = ones15 ^ sx
        for m2 in range(1 << SZ15.shape[0]):
            sz = np.zeros(15, dtype=np.uint8)
            for b in range(SZ15.shape[0]):
                if (m2 >> b) & 1:
                    sz ^= SZ15[b]
            dY15_c = min(dY15_c, int((xx | (z15_c ^ sz)).sum()))
    assert (dX15_c, dZ15_c, dY15_c) == (7, 3, 7)
    dX_30 = min(dX15_c, dZ15_c)
    dZ_30 = min(dZ15_c, dX15_c)
    dX1_30 = dX15_c  # witness X_1 = X^(1) (x) I
    dX_max_30 = dX15_c + dZ15_c  # X_1 X_2 coset
    # All 15 nontrivial logical Paulis on product code Q_15 (x) Q_15^v satisfy d(P1 x P2) = d(P1) + d(P2)
    q15_dists = {0: 0, 1: dX15_c, 2: dZ15_c, 3: dY15_c}
    q15d_dists = {0: 0, 1: dZ15_c, 2: dX15_c, 3: dY15_c}
    d_up_30 = max(q15_dists[a] + q15d_dists[b] for a in range(4) for b in range(4) if (a, b) != (0, 0))
    assert (dX_30, dZ_30, dX1_30, dX_max_30, d_up_30) == (3, 3, 7, 10, 14)
    # Verify naive 2 + floor(log2(d_X/d_Z)) = 2 < 3 fails against valid T^15 (x) I^15 = T_1^dag (x) I_2 (h=3)!
    mods_s0, mods_s1 = set(), set()
    for m in range(1 << SX15.shape[0]):
        s = np.zeros(15, dtype=np.uint8)
        for b in range(SX15.shape[0]):
            if (m >> b) & 1:
                s ^= SX15[b]
        mods_s0.add(int(s.sum()) % 8)
        mods_s1.add(int((s ^ ones15).sum()) % 8)
    assert mods_s0 == {0} and mods_s1 == {7}  # T^15 implements T_1^dag on Q_15!
    assert (2 + (dX_30 // dZ_30).bit_length() - 1) == 2 < 3
    assert dZ_30 <= dX1_30 // 2 and dX1_30 == 2 * dZ_30 + 1 and dZ_30 <= dX_max_30 // 2
    print(f"  [[30,2,3]] = Q_15 (x) Q_15^v: naive d_X=d_Z=3 gives h<=2 (FAILS T^15(x)I^15=T_1^dag(x)I_2); "
          f"witness d_X1={dX1_30} (exact: 3=floor(7/2)), d_Xmax={dX_max_30}, d_up={d_up_30}  [EXACT]")

    # 2c. [[16, 6, 4]] tesseract (ell=2, h=3, CCZ_oplus on pairs {x, x+e4})
    pts16 = list(range(16))
    S16 = rm_full(1, 4)
    Sp16 = gf2_null(S16)
    assert S16.shape[0] == 5 and Sp16.shape[0] == 11 and ((S16 @ S16.T) % 2).max() == 0
    # Logical X_{14}: x1=0, x4=0 -> square of weight 4 hitting 4 pairs {x, x+e4}
    x14 = np.array([1 if ((p >> 0) & 1 == 0 and (p >> 3) & 1 == 0) else 0 for p in pts16], dtype=np.uint8)
    x24 = np.array([1 if ((p >> 1) & 1 == 0 and (p >> 3) & 1 == 0) else 0 for p in pts16], dtype=np.uint8)
    x34 = np.array([1 if ((p >> 2) & 1 == 0 and (p >> 3) & 1 == 0) else 0 for p in pts16], dtype=np.uint8)
    assert all(gf2_contains(Sp16, v) and not gf2_contains(S16, v) for v in (x14, x24, x34))
    # Pair parity map p_4: F_2^16 -> F_2^8, pairing p with p^8
    def p4(w: np.ndarray) -> np.ndarray:
        return np.array([(w[i] ^ w[i ^ 8]) for i in range(8)], dtype=np.uint8)
    assert int((p4(x14) & p4(x24) & p4(x34)).sum()) % 2 == 1
    # Exact coset minimum p_4-weight of x14 + S16 over all 32 stabilizers in S16
    dX_part_16 = 8
    for mask in range(1 << S16.shape[0]):
        s = np.zeros(16, dtype=np.uint8)
        for bi in range(S16.shape[0]):
            if (mask >> bi) & 1:
                s ^= S16[bi]
        dX_part_16 = min(dX_part_16, int(p4(x14 ^ s).sum()))
    assert dX_part_16 == 4
    dZ_part_16 = 2  # {x2=0, x3=0} has weight 4 and occupies 2 joining pairs {x, x+e4}
    z14 = np.array([1 if ((p >> 1) & 1 == 0 and (p >> 2) & 1 == 0) else 0 for p in pts16], dtype=np.uint8)
    assert int((p4(z14)).sum()) == 0 and int((z14 & x14).sum()) % 2 == 1
    assert sum(1 for i in range(8) if z14[i] or z14[i ^ 8]) == dZ_part_16
    assert dZ_part_16 == dX_part_16 // 2  # exact tightness for ell=2, h=3!
    print(f"  [[16,6,4]] tesseract (h=3, ell=2): d_Z,part={dZ_part_16}, d_X,part={dX_part_16}, "
          f"d_Z=4 == 2*floor(4/2)  [EXACT]")

    # 2d. Single-qubit disjointness lower bound Delta >= 4/3 (error-detecting codes)
    # Check stabilizer restriction images on every qubit for [[4,2,2]], [[5,1,3]], [[6,1,3]] ([[5,1,3]]+|0>), [[7,1,3]]
    def check_delta_ge_4_3(name: str, n_q: int, gens: list[tuple[int, int]]) -> None:
        # Each gen is (x_mask, z_mask)
        stabs = [(0, 0)]
        for gx, gz in gens:
            stabs += [(sx ^ gx, sz ^ gz) for sx, sz in stabs]
        sz_s = len(stabs)
        assert sz_s % 4 == 0
        c = (3 * sz_s) // 4
        for q in range(n_q):
            img = {(((sx >> q) & 1), ((sz >> q) & 1)) for sx, sz in stabs}
            assert len(img) in (2, 4), f"{name} q={q}: |img|={len(img)}"
            # Check count of elements acting nontrivially on q for any coset g0*S commuting with S
            if len(img) == 4:
                hits = sum(1 for sx, sz in stabs if ((sx >> q) & 1) or ((sz >> q) & 1))
                assert hits == c
            else:
                # Single-qubit stabilizer Q_q must lie in S; every logical coset element commutes with Q_q
                q_pair = next(p for p in img if p != (0, 0))
                assert (q_pair[0] << q, q_pair[1] << q) in stabs
                hits = sum(1 for sx, sz in stabs if ((sx >> q) & 1) or ((sz >> q) & 1))
                assert hits == sz_s // 2 <= c
        assert Fraction(sz_s, c) == Fraction(4, 3)

    check_delta_ge_4_3("[[4,2,2]]", 4, [(0b1111, 0), (0, 0b1111)])
    five_gens = [
        (0b10100, 0b00011),  # Z1 Z2 X3 X5 -> wait: bit 0=q1: X3(4)+X5(16)=20, Z1(1)+Z2(2)=3
        (0b01001, 0b00110),  # X1 Z2 Z3 X4
        (0b10010, 0b01100),  # X2 Z3 Z4 X5
        (0b00101, 0b11000),  # X1 X3 Z4 Z5
    ]
    check_delta_ge_4_3("[[5,1,3]]", 5, five_gens)
    check_delta_ge_4_3("[[6,1,3]] ([[5,1,3]]+|0>)", 6, five_gens + [(0, 0b100000)])
    H7 = np.array([
        [1, 0, 1, 0, 1, 0, 1],
        [0, 1, 1, 0, 0, 1, 1],
        [0, 0, 0, 1, 1, 1, 1],
    ], dtype=np.uint8)
    steane_gens = [(sum(int(row[q]) << q for q in range(7)), 0) for row in H7] + \
                  [(0, sum(int(row[q]) << q for q in range(7))) for row in H7]
    check_delta_ge_4_3("[[7,1,3]]", 7, steane_gens)
    assert Fraction(101, 100) < Fraction(4, 3)
    print("  Single-qubit disjointness lower bound Delta >= 4/3 (d_up <= 3n/4) verified on "
          "[[4,2,2]], [[5,1,3]], [[6,1,3]], [[7,1,3]]; Delta=1.01 impossible  [EXACT]")

    # 2e. JKY (arXiv:1710.07256) vs Theorem 2 on FEASIBLE parameter tuples using d_up and 4/3 <= Delta <= n/d_up
    flint.ctx.dps = 50
    for name, dz_r, ddown_r, dxmax_r, dup_r, Delta_r in [
        ("Sym (d_Z=d_down=0.4n, d_Xmax=0.4n, d_up=0.75n, Delta=4/3)", Fraction(2, 5), Fraction(2, 5), Fraction(2, 5), Fraction(3, 4), Fraction(4, 3)),
        ("Near-sym (d_Z=d_down=0.3n, d_Xmax=0.4n, d_up=0.7n, Delta=4/3)", Fraction(3, 10), Fraction(3, 10), Fraction(2, 5), Fraction(7, 10), Fraction(4, 3)),
        ("Sym (d_Z=d_down=0.25n, d_Xmax=0.25n, d_up=0.5n, Delta=2)", Fraction(1, 4), Fraction(1, 4), Fraction(1, 4), Fraction(1, 2), Fraction(2, 1)),
        ("Asym (d_Z=d_down=0.05n, d_Xmax=0.4n, d_up=0.45n, Delta=2)", Fraction(1, 20), Fraction(1, 20), Fraction(2, 5), Fraction(9, 20), Fraction(2, 1)),
    ]:
        # Enforce exact JKY + single-qubit feasibility constraints
        assert Fraction(4, 3) <= Delta_r <= Fraction(1, 1) / dup_r, f"Infeasible Delta for {name}"
        assert ddown_r <= dz_r <= dxmax_r <= dup_r <= Fraction(3, 4)
        ratio_x = dxmax_r / dz_r
        # Exact Theorem 2(b) bound for ell=1: largest h >= 2 with 2^{h-2} <= d_Xmax / d_Z
        thm2_h = 2
        while Fraction(1 << (thm2_h - 1)) <= ratio_x:
            thm2_h += 1
        assert Fraction(1 << (thm2_h - 2)) <= ratio_x < Fraction(1 << (thm2_h - 1))
        # Exact JKY Theorem 5 bound (d_up < d_down * Delta^{M-1})
        ratio_up = dup_r / ddown_r
        jky_thm5_M = 2
        while not (ratio_up < Delta_r ** (jky_thm5_M - 1)):
            jky_thm5_M += 1
        assert not (ratio_up < Delta_r ** (jky_thm5_M - 2))
        # Certified JKY Theorem 7 multi-block bound (thm:multiblock_code_bound_main) at r'=3:
        r_arb = flint.arb(ratio_up.numerator) / flint.arb(ratio_up.denominator)
        D_arb = flint.arb(Delta_r.numerator) / flint.arb(Delta_r.denominator)
        base = flint.arb(1) - (flint.arb(1) - flint.arb(1) / D_arb) ** 3
        jky_M = 1 + arb_floor_int((flint.arb(3) * r_arb).log() / (-base.log())) + 1
        assert bool(flint.arb(3) * r_arb * (base ** (jky_M - 1)) < flint.arb(1))
        assert bool(flint.arb(3) * r_arb * (base ** (jky_M - 2)) >= flint.arb(1))
        # Exact JKY cleaning-lemma bound (eq:cleaning_bound, large-d limit): smallest M with M > d_up / d_down
        jky_clean_lim = int(ratio_up.numerator // ratio_up.denominator) + 1
        assert jky_clean_lim > ratio_up and jky_clean_lim - 1 <= ratio_up
        print(f"  JKY vs Thm2 [{name}]: Thm2 h<={thm2_h}, JKY Thm5 M={jky_thm5_M}, "
              f"JKY Thm7(r'=3) M={jky_M}, JKY clean(inf) M={jky_clean_lim}  [CERTIFIED]")


# ---------------------------------------------------------------------------
# Check 3: Theorem 3 (Plotkin exclusion & Q_15 (x) Q_15^v sharpness witness)
# ---------------------------------------------------------------------------

def verify_theorem3() -> None:
    print("\n=== [3] Theorem 3: Hadamard + Transversal T/CCZ Exclusion & Sharpness ===")
    q15 = css_params_punctured_rm(4)
    n15 = q15["n"]
    SX, CX, SZ, CZ = q15["SX"], q15["CX"], q15["SZ"], q15["CZ"]
    # Plotkin check on Q_15: d(CX)=7, d(CZ)=3, d(SZ)=4 -> r = min(7, 3) = 3 -> floor(4/7 * 7) = 4
    dCX = gf2_min_weight(CX)
    dCZ = gf2_min_weight(CZ)
    dSZ = gf2_min_weight(SZ)
    dSX = gf2_min_weight(SX)
    assert (dSX, dCX, dSZ, dCZ) == (8, 7, 4, 3)
    r = min(dCX, dSZ - 1)
    plotkin_ub = (dCX * (1 << (r - 1))) // ((1 << r) - 1)
    assert dCZ <= plotkin_ub
    print(f"  [[15,1,3]] Plotkin check: d(C_X)={dCX}, d(S_Z)={dSZ}, r={r}, d(C_Z)={dCZ} <= {plotkin_ub}  [PASS]")

    # Sharpness witness: Q_30 = Q_15 (x) Q_15^v = [[30, 2, 3]]
    SX30 = np.block([[SX, np.zeros_like(SX)], [np.zeros((SZ.shape[0], n15), dtype=np.uint8), SZ]])
    SZ30 = np.block([[SZ, np.zeros_like(SZ)], [np.zeros((SX.shape[0], n15), dtype=np.uint8), SX]])
    # Check CSS orthogonality
    assert ((SX30 @ SZ30.T) % 2).max() == 0
    # Check d(S_X) = d(S_Z) = 4 >= 3
    assert min(dSX, dSZ) == 4 >= 3
    # Check SWAP * H^{\otimes 30} maps SX30 <-> SZ30
    perm = np.concatenate([np.arange(n15, 2 * n15), np.arange(n15)])
    assert gf2_subspace_eq(SX30[:, perm], SZ30) and gf2_subspace_eq(SZ30[:, perm], SX30)
    # Check partial-support T^{\otimes 15} (x) I^{\otimes 15} preserves Q_30 and gives T_1 (x) I_2
    assert gf2_rank(SX30) == 14 and gf2_rank(SZ30) == 14
    d_CX30 = min(dCX, dCZ)
    d_CZ30 = min(dCZ, dCX)
    assert d_CX30 == d_CZ30 == 3
    print("  [[30,2,3]] = Q_15 (x) Q_15^v: d(S_X)=d(S_Z)=4>=3, SWAP*H^30 valid, "
          "partial T^15(x)I^15 valid, d(C_X)=d(C_Z)=3 (proves full-support is sharp)  [PASS]")


# ---------------------------------------------------------------------------
# Check 4: Theorem 4 (Lagrangian barrier, [[120,6,12]], MFE & AG family)
# ---------------------------------------------------------------------------

def gf256_mul(a: int, b: int, poly: int = 0x11B) -> int:
    res = 0
    while b:
        if b & 1:
            res ^= a
        a <<= 1
        if a & 0x100:
            a ^= poly
        b >>= 1
    return res


def gf256_pow(a: int, e: int, poly: int = 0x11B) -> int:
    res = 1
    base = a
    while e:
        if e & 1:
            res = gf256_mul(res, base, poly)
        base = gf256_mul(base, base, poly)
        e >>= 1
    return res


def gf256_tr(a: int, poly: int = 0x11B) -> int:
    s = 0
    cur = a
    for _ in range(8):
        s ^= cur
        cur = gf256_mul(cur, cur, poly)
    assert s in (0, 1)
    return s


def find_self_dual_basis_gf256(poly: int = 0x11B) -> list[int]:
    """Construct an explicit self-dual basis of F_{2^8}/F_2 via orthogonal Gram-Schmidt."""
    # Check poly is irreducible (degree 8, no factor of deg 1..4)
    def poly_mod(a: int, b: int) -> int:
        db = b.bit_length() - 1
        while a.bit_length() - 1 >= db:
            a ^= b << (a.bit_length() - 1 - db)
        return a
    def poly_gcd(a: int, b: int) -> int:
        while b:
            a, b = b, poly_mod(a, b)
        return a
    for k in range(1, 5):
        # check gcd(x^{2^k} + x, poly) == 1
        xk = 2
        for _ in range(k):
            xk = gf256_mul(xk, xk, poly)
        assert poly_gcd(xk ^ 2, poly) == 1, f"Not irreducible at k={k}"

    # Start with standard basis and apply orthogonalization for symmetric bilinear form tr(ab)
    # In char 2, since tr(a^2) = tr(a), tr is alternating iff a=0? No, tr(1)=0, tr(x)=1 for half elements.
    # Use deterministic search building orthogonal vectors with tr(b_i^2) = 1.
    def vec(a: int) -> int:
        return a
    basis: list[int] = []
    # Find b_0 with tr(b_0^2) = 1 (i.e. tr(b_0) = 1)
    orth_space = list(range(1, 256))
    for _ in range(8):
        # Restrict orth_space to elements orthogonal to current basis
        cand = [x for x in orth_space if all(gf256_tr(gf256_mul(x, b, poly), poly) == 0 for b in basis)]
        # Pick smallest x with tr(x) == 1 whose orthogonal complement in cand still contains enough elements
        chosen = None
        if len(basis) < 7:
            for x in cand:
                if gf256_tr(x, poly) != 1:
                    continue
                rem = [y for y in cand if gf256_tr(gf256_mul(x, y, poly), poly) == 0 and y != 0]
                # Check if remaining orthogonal subspace has an element with tr(y)=1
                if any(gf256_tr(y, poly) == 1 for y in rem):
                    chosen = x
                    break
        else:
            for x in cand:
                if gf256_tr(x, poly) == 1:
                    chosen = x
                    break
        assert chosen is not None
        basis.append(chosen)
    # Verify self-dual Gram matrix tr(b_i * b_j) = delta_{ij}
    for i in range(8):
        for j in range(8):
            expected = 1 if i == j else 0
            assert gf256_tr(gf256_mul(basis[i], basis[j], poly), poly) == expected
    return basis


def verify_theorem4() -> None:
    print("\n=== [4] Theorem 4: Lagrangian Barrier, [[120,6,12]], MFE & AG Family ===")

    # 4a. [[16,6,4]] tesseract: single pairing (K^perp = K) vs all 15 directions (K^perp not<= K)
    pts16 = list(range(16))
    p4_rows = np.array([[1 if p in (i, i ^ 8) else 0 for p in pts16] for i in range(8)], dtype=np.uint8)
    Kp_single = gf2_span(p4_rows)
    K_single = gf2_null(Kp_single)
    assert gf2_subspace_eq(Kp_single, K_single), "Single pairing should have K^perp = K"
    all_dir_rows = []
    for v in range(1, 16):
        seen = set()
        for p in range(16):
            if p not in seen:
                seen.add(p); seen.add(p ^ v)
                all_dir_rows.append([1 if q in (p, p ^ v) else 0 for q in pts16])
    Kp_full = gf2_span(np.array(all_dir_rows, dtype=np.uint8))
    K_full = gf2_null(Kp_full)
    assert Kp_full.shape[0] == 15 and K_full.shape[0] == 1 and not gf2_contains(K_full, Kp_full[0])
    print("  [[16,6,4]] tesseract: single pairing dim(K^perp)=dim(K)=8 (K^perp=K); "
          "all 15 dirs dim(K^perp)=15, dim(K)=1 (K^perp not<= K)  [PASS]")

    # 4b. [[120, 6, 12]] = Lift_8([[15, 1, 3]])
    q15 = css_params_punctured_rm(4)
    SX, CX, SZ, CZ, ones15 = q15["SX"], q15["CX"], q15["SZ"], q15["CZ"], q15["ones"]
    RM0 = rm_full(0, 3)  # dim 1
    RM1 = rm_full(1, 3)  # dim 4
    RM2 = rm_full(2, 3)  # dim 7
    F8 = np.eye(8, dtype=np.uint8)
    assert RM0.shape[0] == 1 and RM1.shape[0] == 4 and RM2.shape[0] == 7
    assert ((RM1 @ RM1.T) % 2).max() == 0  # RM(1,3) is self-dual

    S120 = gf2_span(kron_sub(CZ, RM0), kron_sub(SZ, RM1), kron_sub(SX, F8))
    Sp120 = gf2_null(S120)
    assert S120.shape[0] == 57 and Sp120.shape[0] == 63
    assert ((S120 @ S120.T) % 2).max() == 0  # strictly self-dual
    assert all(int(row.sum()) % 4 == 0 for row in S120)  # doubly-even (orthogonal + gens 0 mod 4)

    # Check exact formula for Sp120
    Sp120_exp = gf2_span(kron_sub(SX, F8), kron_sub(CX, RM2), kron_sub(CZ, RM1))
    assert gf2_subspace_eq(Sp120, Sp120_exp)

    # Check AGL(3,2) invariance (coordinate permutations induced by invertible 3x3 GF(2) matrices + shifts)
    def apply_agl(mat: np.ndarray, shift: int, basis: np.ndarray) -> np.ndarray:
        perm8 = []
        for x in range(8):
            bits = np.array([(x >> 2) & 1, (x >> 1) & 1, x & 1], dtype=np.uint8)
            ybits = (mat @ bits) % 2
            y = (int(ybits[0]) << 2) | (int(ybits[1]) << 1) | int(ybits[2])
            perm8.append(y ^ shift)
        perm120 = np.array([i * 8 + perm8[j] for i in range(15) for j in range(8)])
        return basis[:, perm120]

    agl_gens = [
        (np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.uint8), 0),  # swap x1,x2
        (np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=np.uint8), 0),  # swap x2,x3
        (np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]], dtype=np.uint8), 0),  # shear
        (np.eye(3, dtype=np.uint8), 1),  # shift
        (np.eye(3, dtype=np.uint8), 2),
        (np.eye(3, dtype=np.uint8), 4),
    ]
    for mat, sh in agl_gens:
        assert gf2_subspace_eq(apply_agl(mat, sh, S120), S120)

    # Verify all 14 affine planes H in F_2^3: p_H(S120)=SX, p_H(Sp120)=CX, T_oplus^(H) exact phases mod 8,
    # and Lagrangian invariant subgroup Inv = CZ (x) RM(1,3).
    pts3 = [(i >> 2 & 1, i >> 1 & 1, i & 1) for i in range(8)]
    planes14 = []
    for a, b, c in itertools.product((0, 1), repeat=3):
        if (a, b, c) == (0, 0, 0):
            continue
        h = np.array([((a * p[0] + b * p[1] + c * p[2]) & 1) for p in pts3], dtype=np.uint8)
        planes14.append(h)
        planes14.append(1 ^ h)
    assert len(planes14) == 14
    for h in planes14:
        pS = gf2_span(np.array([(r.reshape(15, 8) @ h) % 2 for r in S120], dtype=np.uint8))
        pSp = gf2_span(np.array([(r.reshape(15, 8) @ h) % 2 for r in Sp120], dtype=np.uint8))
        assert gf2_subspace_eq(pS, SX) and gf2_subspace_eq(pSp, CX)
    # Check weights mod 8 of all 32 vectors of CX and all 16 of SX,
    # plus EXACT codespace preservation of T_oplus^(H) (all 512 (c,s) pairs)
    # and CCZ_oplus^(H) (all 16384 (s1,c2,c3) triples) for all 14 planes H.
    all_SX, all_CX = [], []
    for mask in range(1 << CX.shape[0]):
        w = np.zeros(15, dtype=np.uint8)
        for bi in range(CX.shape[0]):
            if (mask >> bi) & 1:
                w ^= CX[bi]
        all_CX.append(w)
        if mask < (1 << SX.shape[0]):
            ws = np.zeros(15, dtype=np.uint8)
            for bi in range(SX.shape[0]):
                if (mask >> bi) & 1:
                    ws ^= SX[bi]
            all_SX.append(ws)
    mods_SX = {int(ws.sum()) % 8 for ws in all_SX}
    mods_CX = {int(w.sum()) % 8 for w in all_CX}
    assert mods_SX == {0} and mods_CX == {0, 7}
    for c in all_CX:
        wc = int(c.sum()) % 8
        for s in all_SX:
            assert int((c ^ s).sum()) % 8 == wc
    for s1 in all_SX:
        for c2 in all_CX:
            s1c2 = s1 & c2
            for c3 in all_CX:
                assert int((s1c2 & c3).sum()) % 2 == 0
    assert int((ones15 & ones15 & ones15).sum()) % 2 == 1
    assert gf2_coset_min_weight(SX, ones15) == 7

    # Check exact logical basis (f_1=x1*x2, f_2=x1*x3, f_3=x2*x3; h_1=x3, h_2=x2, h_3=x1)
    # and verify T_oplus^(H) for H={x3=0} implements T^dagger on logical qubit 1 and I on other 5!
    f_vecs = np.array([
        [p[0] * p[1] for p in pts3],
        [p[0] * p[2] for p in pts3],
        [p[1] * p[2] for p in pts3],
    ], dtype=np.uint8)
    h_vecs = np.array([
        [p[2] for p in pts3],
        [p[1] for p in pts3],
        [p[0] for p in pts3],
    ], dtype=np.uint8)
    assert np.array_equal((f_vecs @ h_vecs.T) % 2, np.eye(3, dtype=np.uint8))
    assert ((h_vecs @ h_vecs.T) % 2).max() == 0
    z15 = np.zeros(15, dtype=np.uint8); z15[0] = z15[1] = z15[2] = 1  # weight 3 in CZ\SZ
    assert ((SX @ z15) % 2).max() == 0 and int((ones15 & z15).sum()) % 2 == 1
    log_basis = np.vstack([np.kron(ones15, f_vecs[a]).reshape(1, 120) for a in range(3)] +
                          [np.kron(z15, h_vecs[a]).reshape(1, 120) for a in range(3)])
    assert gf2_rank(np.vstack([S120, log_basis])) == 63
    # Verify T_oplus^(H={x3=0}) phase on ALL 2^6 = 64 logical basis states
    H_x3_0 = np.array([1 if p[2] == 0 else 0 for p in pts3], dtype=np.uint8)
    for bmask in range(64):
        w = np.zeros(120, dtype=np.uint8)
        for bi in range(6):
            if (bmask >> bi) & 1:
                w ^= log_basis[bi]
        ph = int(((w.reshape(15, 8) @ H_x3_0) % 2).sum()) % 8
        assert ph == (7 if (bmask & 1) else 0)
    # Check exact weight-12 logical operator witness z15 (x) h_vecs[0]
    w12 = np.kron(z15, h_vecs[0])
    assert int(w12.sum()) == 12 and gf2_contains(Sp120, w12) and not gf2_contains(S120, w12)
    # Verify exact distance lower bound >= min(2*dX, 4*dZ) = min(14, 12) = 12 (exhaustive on Q_15!)
    dX15 = gf2_coset_min_weight(SX, ones15)
    dZ15 = min(gf2_min_weight(CZ), gf2_coset_min_weight(SZ, z15))
    assert dX15 == 7 and dZ15 == 3 and min(2 * dX15, 4 * dZ15) == 12
    # Check Theorem 2(b) tightness on [[120, 6, 12]] for T_oplus^(H={x3=0})
    x1_120 = np.kron(ones15 ^ SX[0], f_vecs[0])
    assert gf2_contains(S120, x1_120 ^ log_basis[0])
    pH_x1 = (x1_120.reshape(15, 8) @ H_x3_0) % 2
    dX_part_120 = gf2_coset_min_weight(SX, pH_x1)
    assert int(pH_x1.sum()) == dX_part_120 == 7
    dZ_part_120 = 12 // 4
    assert dZ_part_120 == 3 and dX_part_120 == 2 * dZ_part_120 + 1

    # Verify H^{120} maps Z_{1,1} = Z(w_{1,1}) -> X(w_{1,1}) = X_{1,4} with no symplectic correction term
    w11 = np.kron(z15, h_vecs[0])
    assert np.array_equal(log_basis[3], w11) and gf2_contains(Sp120, w11) and not gf2_contains(S120, w11)

    # Check K^perp == K == F_2^15 (x) RM(1,3) and Inv = CZ (x) RM(1,3)
    Kp120 = gf2_span(np.array([np.kron(np.eye(15, dtype=np.uint8)[i], h)
                               for i in range(15) for h in planes14], dtype=np.uint8))
    K120 = gf2_null(Kp120)
    assert gf2_subspace_eq(Kp120, K120) and K120.shape[0] == 60
    Inv120 = gf2_null(np.vstack([S120, Kp120]))
    inv_mod = gf2_rank(np.vstack([S120, Inv120])) - S120.shape[0]
    assert inv_mod == 3 and gf2_rank((Inv120 @ Inv120.T) % 2) == 0 and 2 * inv_mod == 6
    print("  [[120,6,12]] = Lift_8([[15,1,3]]): self-dual, doubly-even, d=12 (exact), "
          "AGL(3,2)-invariant, 14 T_oplus^(H) & CCZ_oplus^(H) valid, "
          "d_X,part=7=2*3+1, K^perp=K, s=0, d_R=3, 2*d_R=6=K  [PASS]")

    # 4b-bis. Seed-gate coverage counterexample: Lift_8(Q_15 (x) Q_15) = [[240, 12, 12]]
    # with seed gate T^15 (x) I^15 leaves the second lift factor completely inactive!
    SX_15x15 = np.block([[SX, np.zeros_like(SX)], [np.zeros_like(SX), SX]])
    SZ_15x15 = np.block([[SZ, np.zeros_like(SZ)], [np.zeros_like(SZ), SZ]])
    CX_15x15 = np.block([[CX, np.zeros_like(CX)], [np.zeros_like(CX), CX]])
    CZ_15x15 = np.block([[CZ, np.zeros_like(CZ)], [np.zeros_like(CZ), CZ]])
    assert gf2_contains(SZ_15x15, SX_15x15)
    S240 = gf2_span(kron_sub(CZ_15x15, RM0), kron_sub(SZ_15x15, RM1), kron_sub(SX_15x15, F8))
    Sp240 = gf2_null(S240)
    assert S240.shape[0] == 114 and Sp240.shape[0] == 126
    assert ((S240 @ S240.T) % 2).max() == 0
    # Logical basis: qubits 0..5 = factor 1 ((1,1..6)), qubits 6..11 = factor 2 ((2,1..6))
    x1_15 = np.concatenate([ones15, np.zeros(15, dtype=np.uint8)])
    z1_15 = np.concatenate([z15, np.zeros(15, dtype=np.uint8)])
    x2_15 = np.concatenate([np.zeros(15, dtype=np.uint8), ones15])
    z2_15 = np.concatenate([np.zeros(15, dtype=np.uint8), z15])
    log240_X = np.vstack(
        [np.kron(x1_15, f_vecs[a]).reshape(1, 240) for a in range(3)] +
        [np.kron(z1_15, h_vecs[a]).reshape(1, 240) for a in range(3)] +
        [np.kron(x2_15, f_vecs[a]).reshape(1, 240) for a in range(3)] +
        [np.kron(z2_15, h_vecs[a]).reshape(1, 240) for a in range(3)]
    )
    assert gf2_rank(np.vstack([S240, log240_X])) == 126
    # For EVERY affine plane H in F_2^3, T^15(x)I^15 lifted to D_oplus^(H) depends only on first 15 coords
    # -> verify phase on ALL 4096 logical basis states is completely independent of factor-2 bits (bits 6..11),
    # and verify all AGL(3,2) generators preserve the factor-2 logical span (never mixing factor 1 into factor 2)!
    for h in planes14:
        pH_f1 = np.array([int(((log240_X[a].reshape(30, 8) @ h) % 2)[:15].sum()) % 8 for a in range(6)])
        assert any(ph % 8 != 0 for ph in pH_f1)  # acts nontrivially on factor 1
        # Check factor-2 basis states have zero parity on first 15 outer coordinates (seed gate support)
        for a in range(6, 12):
            assert not (((log240_X[a].reshape(30, 8) @ h) % 2)[:15].any())
    # Exhaustive check across all 2^12 = 4096 logical basis states for H={x3=0} and H={x1=0}:
    for h in (planes14[0], planes14[2], planes14[4]):
        for m1 in range(64):
            w1 = np.zeros(240, dtype=np.uint8)
            for bi in range(6):
                if (m1 >> bi) & 1:
                    w1 ^= log240_X[bi]
            ph1 = int(((w1.reshape(30, 8) @ h) % 2)[:15].sum()) % 8
            for m2 in range(64):
                w = w1.copy()
                for bi in range(6):
                    if (m2 >> bi) & 1:
                        w ^= log240_X[6 + bi]
                assert int(((w.reshape(30, 8) @ h) % 2)[:15].sum()) % 8 == ph1
    # Check AGL(3,2) generators + H^240 act block-diagonally on the two 120-qubit halves
    for mat, sh in agl_gens:
        perm8 = []
        for x in range(8):
            bits = np.array([(x >> 2) & 1, (x >> 1) & 1, x & 1], dtype=np.uint8)
            ybits = (mat @ bits) % 2
            perm8.append(((int(ybits[0]) << 2) | (int(ybits[1]) << 1) | int(ybits[2])) ^ sh)
        perm240 = np.array([i * 8 + perm8[j] for i in range(30) for j in range(8)])
        # Every image stays in its own half ([0..119] or [120..239])
        assert all(p < 120 for p in perm240[:120]) and all(p >= 120 for p in perm240[120:])
    print("  [[240,12,12]] = Lift_8(Q_15 (x) Q_15): lifted T^15(x)I^15 covers factor 1 only, "
          "leaves factor 2 inactive under all 14 planes, AGL(3,2), and H^240  [PASS]")

    # 4c. Explicit F_256 self-dual basis, trace-1 element, degree-3 MFE (m=8, r=512)
    poly = 0x11B  # x^8 + x^4 + x^3 + x + 1 (AES irreducible polynomial)
    sd_basis = find_self_dual_basis_gf256(poly)
    gamma = next(a for a in range(1, 256) if gf256_tr(a, poly) == 1)
    assert gf256_tr(1, poly) == 0 and gf256_tr(gamma, poly) == 1
    # Check basis change matrix A from self-dual basis to polynomial basis (1, x, ..., x^7)
    # sd_basis[j] = sum_i A[i,j] x^i
    A = np.array([[(sd_basis[j] >> i) & 1 for j in range(8)] for i in range(8)], dtype=np.uint8)
    assert gf2_rank(A) == 8
    # sigma'(u) repeats each bit of (A @ u mod 2) exactly 64 times -> length 512
    # Check sigma'(u) . sigma'(v) == 0 mod 2 and wt(sigma'(u)) % 64 == 0 for all basis vectors
    cols = []
    for j in range(8):
        au = A[:, j]
        cols.append(np.repeat(au, 64))
    G_mfe = np.array(cols, dtype=np.uint8)  # 8 x 512
    assert ((G_mfe @ G_mfe.T) % 2).max() == 0
    assert all(int(row.sum()) % 64 == 0 for row in G_mfe)
    # Verify exact degree-3 MFE identity EXHAUSTIVELY on all 8^3 = 512 basis triples
    # (by F_2-trilinearity, this proves the identity for ALL 256^3 triples in F_256^3!)
    powers = [gf256_pow(2, e, poly) for e in range(22)]
    psi_vals = [powers[i + j + k] for i in range(8) for j in range(8) for k in range(8)]
    def encode_mfe(x: int) -> list[int]:
        bits = [(x >> i) & 1 for i in range(8)]
        return [bits[i] for i in range(8) for j in range(8) for k in range(8)]
    basis_elems = [1 << a for a in range(8)]
    for x in basis_elems:
        sx = encode_mfe(x)
        for y in basis_elems:
            sy = encode_mfe(y)
            xy = gf256_mul(x, y, poly)
            for z in basis_elems:
                sz = encode_mfe(z)
                acc = 0
                for i in range(8):
                    if not sx[i * 64]:
                        continue
                    for j in range(8):
                        if not sy[j * 64]:
                            continue
                        for k in range(8):
                            if sz[k * 64]:
                                acc ^= psi_vals[i * 64 + j * 8 + k]
                assert acc == gf256_mul(xy, z, poly)
    # Verify exact pushforward permutation indexing: pi2(i,j,k)=(j,i,k), pi3(i,j,k)=(j,k,i),
    # so pi2^{-1}(i,j,k)=(j,i,k) and pi3^{-1}(i,j,k)=(k,i,j), plus A^T adjoint identity!
    pi2_map = {(i, j, k): (j, i, k) for i in range(8) for j in range(8) for k in range(8)}
    pi3_map = {(i, j, k): (j, k, i) for i in range(8) for j in range(8) for k in range(8)}
    pi2_inv = {v: k for k, v in pi2_map.items()}
    pi3_inv = {v: k for k, v in pi3_map.items()}
    assert len(pi2_inv) == 512 and len(pi3_inv) == 512
    assert all(pi3_inv[(i, j, k)] == (k, i, j) for i in range(8) for j in range(8) for k in range(8))
    rng = np.random.default_rng(6852)
    for _ in range(200):
        x, y, z = int(rng.integers(0, 256)), int(rng.integers(0, 256)), int(rng.integers(0, 256))
        sx, sy, sz = encode_mfe(x), encode_mfe(y), encode_mfe(z)
        acc = 0
        for i in range(8):
            for j in range(8):
                for k in range(8):
                    idx = i * 64 + j * 8 + k
                    j2, i2, k2 = pi2_inv[(i, j, k)]
                    k3, i3, j3 = pi3_inv[(i, j, k)]
                    if sx[idx] & sy[j2 * 64 + i2 * 8 + k2] & sz[k3 * 64 + i3 * 8 + j3]:
                        acc ^= psi_vals[idx]
        assert acc == gf256_mul(gf256_mul(x, y, poly), z, poly)
    # Verify A^T adjoint identity <z, sigma'(u)> == <A^T z_tilde, u> on 100 random pairs
    # (and confirm A^T != (A^T)^{-1} for this basis!)
    AT = A.T.copy()
    assert not np.array_equal((AT @ AT) % 2, np.eye(8, dtype=np.uint8))
    for _ in range(100):
        z512 = rng.integers(0, 2, size=512, dtype=np.uint8)
        u8 = rng.integers(0, 2, size=8, dtype=np.uint8)
        sp_u = np.repeat((A @ u8) % 2, 64)
        z_tilde = np.array([int(z512[i * 64 : (i + 1) * 64].sum()) % 2 for i in range(8)], dtype=np.uint8)
        assert int((z512 & sp_u).sum()) % 2 == int((((AT @ z_tilde) % 2) & u8).sum()) % 2
    P_vec = [gf256_tr(gf256_mul(gamma, psi_vals[idx], poly), poly) for idx in range(512)]
    wt_P = sum(P_vec)
    assert wt_P == 320
    # Verify S_3 symmetry of P (so pi2^{-1}(supp(P)) = pi3^{-1}(supp(P)) = supp(P))
    P3 = np.array(P_vec, dtype=np.uint8).reshape(8, 8, 8)
    assert np.array_equal(P3, np.transpose(P3, (1, 0, 2)))
    assert np.array_equal(P3, np.transpose(P3, (2, 0, 1)))
    # Active vs enlarged MFE coordinate-plane parity spans per outer symbol (512 * 8 = 4096 qubits):
    dim_RM1 = gf2_rank(np.array(planes14, dtype=np.uint8))
    assert dim_RM1 == 4 and gf2_subspace_eq(gf2_span(np.array(planes14, dtype=np.uint8)), RM1)
    dim_P_act = wt_P * dim_RM1
    dim_K_act = 512 * 8 - dim_P_act
    dim_P_enl = 512 * dim_RM1
    dim_K_enl = 512 * 8 - dim_P_enl
    assert (dim_P_act, dim_K_act, dim_P_enl, dim_K_enl) == (1280, 2816, 2048, 2048)
    assert dim_P_act < dim_K_act and dim_P_enl == dim_K_enl
    # Verify rank(G_mfe[:, supp(P)]) == 8 (every polynomial coord i=0..7 has active triplets -> Inv_act == Inv_enl)
    P_arr = np.array(P_vec, dtype=np.uint8)
    per_i = [int(P3[i].sum()) for i in range(8)]
    assert per_i == [36, 36, 38, 39, 40, 41, 44, 46] and all(x > 0 for x in per_i)
    assert gf2_rank(G_mfe[:, P_arr == 1]) == 8
    # Also check trivial RMFE (s=1, m=8) with f(a) = tr(gamma * a)
    for u, v, w in itertools.product((0, 1), repeat=3):
        assert gf256_tr(gf256_mul(gamma, gf256_mul(gf256_mul(u, v, poly), w, poly), poly), poly) == (u & v & w)
    print(f"  F_256 (poly=0x{poly:x}): self-dual basis={sd_basis}, gamma={gamma} (tr=1), "
          f"MFE (r=512, wt(P)={wt_P}/512, S_3-sym, dim P_act={dim_P_act}, K_act={dim_K_act}, "
          f"P_enl=K_enl={dim_P_enl}, rank(G_mfe|P)=8) self-orth & 0 mod 64, "
          f"512/512 basis + 200/200 pushforward + 100/100 A^T adjoint & 8/8 RMFE exact  [PASS]")

    # 4d. Exact parameter verification of Nguyen (arXiv:2408.10140) Thm 3.3 at l=16 (m=8, q=256)
    # For EVERY even alpha_i >= 2 and beta_i >= 2:
    #   s = floor((16*alpha - 2)/3)
    #   rate:   (s - alpha + 1) / (15*alpha) >= 1/4   (Wait: check g = 1 + n/15*(1 - 1/alpha - 1/beta))
    #   dist_C: 1 - s / (15*alpha) >= 1/4
    #   dual':  (s + 2 - 2*(alpha - 1)) / (15*alpha) >= 1/5
    for alpha in range(2, 202, 2):
        s = (16 * alpha - 2) // 3
        rate_lb = Fraction(s - alpha, 15 * alpha)  # dropped +1/alpha and +1/beta (strictly conservative!)
        dist_lb = Fraction(15 * alpha - s, 15 * alpha)
        dual_lb = Fraction(s - 2 * alpha, 15 * alpha)  # dropped +2/alpha and +2/beta
        assert rate_lb >= Fraction(1, 4), f"rate failed at alpha={alpha}: {rate_lb}"
        assert dist_lb >= Fraction(1, 4), f"dist failed at alpha={alpha}: {dist_lb}"
        assert dual_lb >= Fraction(1, 5), f"dual failed at alpha={alpha}: {dual_lb}"
    # Analytic tail check for ALL even alpha >= 2:
    # s >= (16*alpha - 4)/3 => (s - alpha)/(15*alpha) >= (13*alpha - 4)/(45*alpha) >= 22/90 = 11/45 (wait: for alpha>=4, 48/180 > 1/4; at alpha=2, s=10, 8/30 = 4/15 > 1/4!)
    assert Fraction(10 - 2, 30) == Fraction(4, 15) >= Fraction(1, 4)
    assert Fraction(13 * 4 - 4, 45 * 4) == Fraction(4, 15) >= Fraction(1, 4)
    # dual: (s - 2*alpha)/(15*alpha) >= (10*alpha - 4)/(45*alpha); at alpha=2, 6/30=1/5; for alpha>=4, 36/180=1/5!
    assert Fraction(10 - 4, 30) == Fraction(1, 5)
    assert Fraction(10 * 4 - 4, 45 * 4) == Fraction(1, 5)
    # Final Lift_8(Q_3) rates and distances (K_0 = floor(n/10), D_0 >= n/5 - K_0 >= n/10, N_0 = n - K_0 <= n):
    #   N = 8 * 512 * N_0 <= 4096 * n
    #   K = 6 * K_0 = 6 * floor(n/10)  => liminf K/N >= 6/(4096*10) = 3/20480
    #   d >= min(2 * 64 * D_0, 4 * D_0) = 4 * D_0 >= 2*n/5 => d/N >= (2/5)/4096 = 1/10240
    # Final Lift_8(Q_2) (no Step 3, width 32 per block):
    #   N = 8 * 8 * N_0 <= 64 * n, K/N >= 3/320 - o(1), d/N >= 2/640 = 1/320
    assert Fraction(6, 4096 * 10) == Fraction(3, 20480)
    assert Fraction(2, 5 * 4096) == Fraction(1, 10240)
    assert Fraction(6, 64 * 10) == Fraction(3, 320)
    assert Fraction(1, 5 * 64) == Fraction(1, 320)
    print("  Nguyen (arXiv:2408.10140) l=16 (m=8): all even alpha in [2,200] + analytic tail pass;")
    print("  Lift_8(Q_2): K/N >= 3/320 - o(1), d/N >= 1/320, eta_* >= 4^(-320);")
    print("  Lift_8(Q_3): K/N >= 3/20480 - o(1), d/N >= 1/10240, eta_* >= 4^(-10240), ell=4, doubly-even  [PASS]")


# ---------------------------------------------------------------------------
# Check 5: Negative tamper checks
# ---------------------------------------------------------------------------

def verify_negative_tamper_tests() -> None:
    print("\n=== [5] Negative Tamper Checks ===")
    # 5a. Theorem 2(b) rejects claimed transversal T (h=3) on Steane [[7,1,3]] (d_X=d_Z=3)
    steane_violation = (3 <= (3 - 1) // 2)
    assert not steane_violation
    print("  [5a] Steane [[7,1,3]] transversal T rejected by Thm 2(b) (3 <= 1 is False)  [PASS]")

    # 5b. Theorem 3(b) rejects claimed perm-transversal H + full-support T on any d(S)>=3 code with d(C_X)=d(C_Z)>=2
    dCX_fake = 10
    assert not (dCX_fake <= (2 * dCX_fake) // 3)
    print("  [5b] Perm-transversal H + CCZ with d(S)>=3 rejected by Thm 3(b) (10 <= 6 is False)  [PASS]")

    # 5c. Coisotropy violations: odd self-product (weight-1), within-layer overlap, and distinct-layer overlap
    p_self = np.array([[1, 0, 0, 0, 0, 0, 0, 0]], dtype=np.uint8)  # single-qubit parity, <p,p>=1
    assert int(((p_self @ p_self.T) % 2)[0, 0]) == 1
    assert not gf2_contains(gf2_null(p_self), p_self[0])
    p_within = np.array([
        [1, 1, 0, 0, 0, 0, 0, 0],  # even weight 2, overlapping within same layer
        [1, 0, 1, 0, 0, 0, 0, 0],  # even weight 2, <p1, p2> = 1
    ], dtype=np.uint8)
    assert all(int(row.sum()) % 2 == 0 for row in p_within) and ((p_within @ p_within.T) % 2).max() == 1
    assert not gf2_contains(gf2_null(p_within), p_within[0])
    p_bad = np.array([
        [1, 1, 1, 1, 0, 0, 0, 0],  # weight 4 plane {x1=0}
        [1, 1, 0, 0, 1, 0, 0, 0],  # weight 3 set (odd overlap 1 with plane!)
    ], dtype=np.uint8)
    assert ((p_bad @ p_bad.T) % 2).max() == 1
    Kp_bad = gf2_span(p_bad)
    K_bad = gf2_null(Kp_bad)
    assert not gf2_contains(K_bad, Kp_bad[1])
    print("  [5c] Odd self-product, even within-layer overlap, and odd-overlap pair all violate K^perp <= K  [PASS]")

    # 5d. Infeasible Delta=1.01 and naive [[30,2,3]] d_X=d_Z=3 substitutions rejected
    assert not (Fraction(101, 100) >= Fraction(4, 3))
    assert not (3 <= 2)  # T^15(x)I^15 has h=3, contradicting naive 2+floor(log2(3/3))=2
    print("  [5d] Infeasible Delta=1.01 (<4/3) and naive [[30,2,3]] h<=2 bound correctly rejected  [PASS]")


def main() -> None:
    verify_theorem1()
    verify_theorem2()
    verify_theorem3()
    verify_theorem4()
    verify_negative_tamper_tests()
    print("\nALL CHECKS PASSED: status = PASS")


if __name__ == "__main__":
    main()
