"""
# ================================================================
# Project:
# Finite-Size Pauli Correlations in Random k-Uniform Hypergraphs
#
# Author: Ahmad Akhound
# Version: 1.0.0
# Date: 2026-12-20
#
# Purpose:
# Independent validation of the exact finite-n expressions for the
# XX, YY and X1 Pauli correlations (Eqs. finite-xx-fa, finite-yy-fa,
# finite-x-fa of the accompanying paper).
#
# Checks:
#   (1) explicit state-vector average over all 2^10 subsets of
#       retained hyperedges, for (n, k) = (5, 3) and c = 1;
#   (2) direct summation over x in {0,1}^n for
#       (n, k) in {(5,3), (6,3), (6,4), (7,4), (7,5)} and c = 1;
#   (3) sensitivity to the scaling of c_n (k = 3, n = 160).
#
# Requirements: Python >= 3.10, NumPy >= 1.23.
# # Usage: python validate_exact_formulas.py
# ================================================================
"""
import itertools, math
import numpy as np

def formulas(n, k, c):
    M = math.comb(n, k); mq = 2.0 * c / M - 1.0          # -q
    A = lambda w: 2 * math.comb(w, k - 1) + math.comb(w, k - 2)
    B = lambda w: 2 * math.comb(w, k - 1)
    xx = sum(math.comb(n - 2, w) * (mq ** A(w) + mq ** B(w)) for w in range(n - 1)) / 2 ** (n - 1)
    yy = sum(math.comb(n - 2, w) * (mq ** B(w) - mq ** A(w)) for w in range(n - 1)) / 2 ** (n - 1)
    x1 = sum(math.comb(n - 1, w) * mq ** math.comb(w, k - 1) for w in range(n)) / 2 ** (n - 1)
    return abs(xx), abs(yy), abs(x1)

# (1) state-vector average, n=5, k=3, c=1 -------------------------------------------------
n, k, c = 5, 3, 1.0
edges = list(itertools.combinations(range(n), k)); M = len(edges); eps = c / M
xs = list(itertools.product([0, 1], repeat=n))
emask = np.array([[int(all(x[j] for j in e)) for x in xs] for e in edges])
rho = np.zeros((2 ** n, 2 ** n))
for F in itertools.product([0, 1], repeat=M):               # 1 = hyperedge kept
    p = np.prod([(1 - eps) if f else eps for f in F])
    psi = (-1.0) ** ((np.array(F) @ emask) % 2) / 2 ** (n / 2)
    rho += p * np.outer(psi, psi)
X = np.array([[0, 1], [1, 0]]); Y = np.array([[0, -1j], [1j, 0]]); I = np.eye(2)
def op(*ps):
    o = np.eye(1)
    for p in ps: o = np.kron(o, p)
    return o
sv = [abs(np.trace(op(*ps) @ rho)) for ps in ((X, X, I, I, I), (Y, Y, I, I, I), (X, I, I, I, I))]
print("(1) state vector :", np.round(sv, 12))
print("    formulas     :", np.round(formulas(5, 3, 1.0), 12))

# (2) direct sum over x ---------------------------------------------------------------------
def direct(n, k, c, P):
    M = math.comb(n, k); eps = c / M
    E = list(itertools.combinations(range(n), k))
    R = [j for j, p in enumerate(P) if p in "XY"]; b = P.count("Y")
    s = [1 if p in "YZ" else 0 for p in P]; tot = 0.0
    for x in itertools.product([0, 1], repeat=n):
        xr = list(x)
        for j in R: xr[j] ^= 1
        fac = 1.0
        for e in E:
            d = (all(x[j] for j in e) + all(xr[j] for j in e)) % 2
            if d: fac *= -(1 - 2 * eps)
        tot += (-1) ** sum(si * xi for si, xi in zip(s, x)) * fac
    return abs((1j) ** b * tot / 2 ** n)
print("(2) direct sum vs formulas (max abs difference):")
for n, k in [(5, 3), (6, 3), (6, 4), (7, 4), (7, 5)]:
    f = formulas(n, k, 1.0)
    d = [direct(n, k, 1.0, P + "I" * (n - len(P))) for P in ("XX", "YY", "X")]
    print("    n=%d k=%d  %.2e" % (n, k, max(abs(a - b) for a, b in zip(f, d))))

# (3) scaling of c_n ------------------------------------------------------------------------
n, k = 160, 3; M = math.comb(n, k)
print("(3) k=3, n=160, D_{X1X2}:")
for lab, cn in (("c=1", 1.0), ("c=sqrt(n)", n ** 0.5), ("c=n", float(n)),
                ("c=n^1.5", n ** 1.5), ("eps=1e-3 (c=eps*M)", 1e-3 * M)):
    print("    %-20s %.4f" % (lab, formulas(n, k, cn)[0]))
