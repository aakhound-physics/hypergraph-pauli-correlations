
# ================================================================
# Project:
# Finite-Size Pauli Correlations in Random k-Uniform Hypergraphs
#
# Author: Ahmad Akhound
# Version: 1.0.0
# Date: 2026-12-20
#
# Purpose:
# Deterministic numerical evaluation of the exact finite-n
# expressions for XX, YY and X1 Pauli correlations.
#
# Mathematical basis:
# Eqs. (finite-xx-fa), (finite-yy-fa), (finite-x-fa)
#
# Cases: k = 3, 4, 5
# Noise parameter: c = 1 (configurable)
#
# Requirements:
# Python >= 3.10
# NumPy >= 1.23
# Matplotlib >= 3.7
#
# No Monte Carlo sampling is used.
# ================================================================

import math
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# ------------------------------------------------
# 1. USER CONFIGURATION
# ------------------------------------------------

K_VALUES = (3, 4, 5)

C_NOISE = 1.0

N_MAX = 160

FIGURE_SIZE = (14, 4.5)

OUTPUT_DIR = Path("results")


# ------------------------------------------------
# 2. MATHEMATICAL UTILITIES
# ------------------------------------------------

def binomial_coefficient(n, r):
    """Integer binomial coefficient with zero outside its range."""
    if r < 0 or r > n:
        return 0
    return math.comb(n, r)


def binomial_half_pmf(N):
    """
    Stable probabilities for W ~ Bin(N, 1/2).

    The recurrence starts at the mode to avoid underflow
    for the lower-tail probabilities.
    """
    probabilities = np.zeros(N + 1, dtype=float)

    mode = N // 2
    probabilities[mode] = 1.0

    # Forward recurrence
    for w in range(mode, N):
        probabilities[w + 1] = (
            probabilities[w] * (N - w) / (w + 1)
        )

    # Backward recurrence
    for w in range(mode, 0, -1):
        probabilities[w - 1] = (
            probabilities[w] * w / (N - w + 1)
        )

    probabilities /= math.fsum(probabilities.tolist())

    return probabilities


def minus_q_power(exponent, M, c):
    """
    Compute (-q)^exponent accurately, where

        q = 1 - 2c/M.

    Thus the base is 2c/M - 1.

    Integer parity is preserved explicitly.
    """
    if exponent == 0:
        return 1.0

    ratio = 2.0 * c / M
    base = ratio - 1.0

    if base == 0.0:
        return 0.0

    if base < 0.0:
        sign = -1.0 if exponent % 2 else 1.0
        log_abs = math.log1p(-ratio)
    else:
        sign = 1.0
        log_abs = math.log(base)

    log_value = exponent * log_abs

    if log_value < -745.0:
        magnitude = 0.0
    else:
        magnitude = math.exp(log_value)

    return sign * magnitude


def binary_digit_sum(m):
    """Number of ones in the binary representation of m."""
    return int(m).bit_count()


# ------------------------------------------------
# 3. ANALYTICAL ASYMPTOTIC LIMITS
# ------------------------------------------------

def asymptotic_limits(k):

    s_k2 = binary_digit_sum(k - 2)
    s_k1 = binary_digit_sum(k - 1)

    return {
        "XX": 1.0 - 2.0 ** (-s_k2),
        "YY": 2.0 ** (-s_k2),
        "X1": abs(1.0 - 2.0 ** (1 - s_k1)),
    }


# ------------------------------------------------
# 4. EXACT FINITE-SIZE CORRELATIONS
# ------------------------------------------------

def finite_size_correlations(n, k, c=1.0):
    """
    Evaluate the exact finite-size expressions:

        D_XX(n,k,c)
        D_YY(n,k,c)
        D_X1(n,k,c)

    using binomial probability weights.

    No stochastic sampling is performed.
    """

    if not (k >= 3 and n >= k):
        raise ValueError("Require n >= k >= 3.")

    M = math.comb(n, k)

    if not (0.0 <= c <= M):
        raise ValueError("Require 0 <= c <= binom(n,k).")

    # W ~ Bin(n-2, 1/2)
    probabilities = binomial_half_pmf(n - 2)

    xx_terms = []
    yy_terms = []

    for w, probability in enumerate(probabilities):

        B = 2 * binomial_coefficient(w, k - 1)

        A = (
            B
            + binomial_coefficient(w, k - 2)
        )

        power_A = minus_q_power(A, M, c)
        power_B = minus_q_power(B, M, c)

        xx_terms.append(
            probability * (power_A + power_B)
        )

        yy_terms.append(
            probability * (power_B - power_A)
        )

    # Exact finite-size expressions evaluated numerically
    D_XX = 0.5 * abs(math.fsum(xx_terms))
    D_YY = 0.5 * abs(math.fsum(yy_terms))

    # W1 ~ Bin(n-1, 1/2)
    probabilities_x1 = binomial_half_pmf(n - 1)

    x1_terms = []

    for w, probability in enumerate(probabilities_x1):

        exponent = binomial_coefficient(w, k - 1)

        power = minus_q_power(exponent, M, c)

        x1_terms.append(probability * power)

    D_X1 = abs(math.fsum(x1_terms))

    # Guard against insignificant floating-point deviations
    tolerance = 1e-10

    for value in (D_XX, D_YY, D_X1):
        if value > 1.0 + tolerance:
            raise ArithmeticError(
                "A correlation exceeded its physical bound."
            )

    return {
        "XX": min(1.0, D_XX),
        "YY": min(1.0, D_YY),
        "X1": min(1.0, D_X1),
    }


# ------------------------------------------------
# 5. COMPUTE ALL DATA
# ------------------------------------------------

results = {}

for k in K_VALUES:

    n_values = np.arange(k, N_MAX + 1)

    xx_values = []
    yy_values = []
    x1_values = []

    for n in n_values:

        values = finite_size_correlations(
            n=n,
            k=k,
            c=C_NOISE
        )

        xx_values.append(values["XX"])
        yy_values.append(values["YY"])
        x1_values.append(values["X1"])

    results[k] = {
        "n": n_values,
        "XX": np.array(xx_values),
        "YY": np.array(yy_values),
        "X1": np.array(x1_values),
        "limits": asymptotic_limits(k),
    }

print("Numerical evaluation completed successfully.")

for k in K_VALUES:
    print(f"\nk = {k}")
    print("Asymptotic limits:", results[k]["limits"])


# ------------------------------------------------
# 6. PUBLICATION-QUALITY FIGURE
# ------------------------------------------------

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.linewidth": 0.9,
    "savefig.dpi": 600,
})

fig, axes = plt.subplots(
    1, 3,
    figsize=FIGURE_SIZE,
    constrained_layout=True
)

observables = [
    ("XX", r"$D_{X_1X_2}(n,k,c)$"),
    ("YY", r"$D_{Y_1Y_2}(n,k,c)$"),
    ("X1", r"$D_{X_1}(n,k,c)$"),
]

panel_labels = ["(a)", "(b)", "(c)"]

for ax, (observable, title), panel in zip(
    axes, observables, panel_labels
):

    ax.set_title(f"{panel}  {title}", pad=10)

    for k in K_VALUES:

        data = results[k]

        line, = ax.plot(
            data["n"],
            data[observable],
            linewidth=1.8,
            marker="o",
            markersize=3.0,
            markevery=max(1, len(data["n"]) // 12),
            label=fr"$k={k}$"
        )

        # Analytical asymptotic limit
        limit = data["limits"][observable]

        ax.axhline(
            limit,
            linestyle="--",
            linewidth=1.2,
            color=line.get_color(),
            alpha=0.8
        )

    ax.set_xlabel(r"Number of qubits, $n$")

    ax.set_ylabel(r"Absolute correlation")

    ax.set_ylim(-0.02, 1.02)

    ax.set_xlim(left=K_VALUES[0], right=N_MAX)

    ax.grid(
        True,
        which="major",
        linewidth=0.6,
        alpha=0.25
    )

    ax.tick_params(
        direction="in",
        top=True,
        right=True
    )

    ax.legend(
        frameon=False,
        loc="best"
    )

fig.suptitle(
    rf"Finite-size Pauli correlations ($c={C_NOISE:g}$)",
    fontsize=13
)


# ================================================================
# 7. EXPORT FIGURE, DATA AND TABLE ROWS
# ================================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

stem = "finite_size_pauli_correlations"

fig.savefig(OUTPUT_DIR / f"{stem}.pdf", format="pdf", bbox_inches="tight")
fig.savefig(OUTPUT_DIR / f"{stem}.svg", format="svg", bbox_inches="tight")
fig.savefig(OUTPUT_DIR / f"{stem}.png", format="png", dpi=600,
            bbox_inches="tight")

# Numerical data (CSV)
with open(OUTPUT_DIR / "finite_size_pauli_data.csv", "w",
          newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["n", "k", "c", "D_XX", "D_YY", "D_X1",
                     "Limit_XX", "Limit_YY", "Limit_X1"])
    for k in K_VALUES:
        data = results[k]
        limits = data["limits"]
        for i, n in enumerate(data["n"]):
            writer.writerow([int(n), k, C_NOISE,
                             data["XX"][i], data["YY"][i], data["X1"][i],
                             limits["XX"], limits["YY"], limits["X1"]])

# LaTeX rows of the finite-size table
N_TABLE = (20, 40, 80, 160)


def format_value(v):
    if v >= 1e-4:
        return f"{v:.4f}"
    if v >= 1e-5:
        e = int(math.floor(math.log10(v)))
        return rf"{v / 10**e:.0f}\times10^{{{e}}}"
    return r"<10^{-5}"


rows = []
for k in K_VALUES:
    for n in N_TABLE:
        i = n - k          # index in np.arange(k, N_MAX + 1)
        vals = [results[k]["XX"][i], results[k]["YY"][i], results[k]["X1"][i]]
        cells = " & ".join(rf"\({format_value(x)}\)" for x in vals)
        rows.append(rf"\({k}\) & \({n}\) & {cells}\\")
    rows.append(r"\hline")

(OUTPUT_DIR / "table_finite_values_rows.tex").write_text(
    "\n".join(rows), encoding="utf-8")
print("\nTable rows (LaTeX):")
print("\n".join(rows))

# ================================================================
# 8. PACKAGE RESULTS (Colab download is optional)
# ================================================================

from zipfile import ZipFile, ZIP_DEFLATED

zip_path = Path("finite_size_pauli_results.zip")
with ZipFile(zip_path, "w", ZIP_DEFLATED) as archive:
    for path in sorted(OUTPUT_DIR.iterdir()):
        archive.write(path, arcname=path.name)

print("\nAll outputs saved in:", OUTPUT_DIR.resolve())
for path in sorted(OUTPUT_DIR.iterdir()):
    print(f"  {path.name} - {path.stat().st_size / 1024:.1f} KB")

plt.show()

try:
    from google.colab import files      # only available in Google Colab
    files.download(str(zip_path))
except ImportError:
    print("Results packaged in:", zip_path.resolve())
