import numpy as np
import scipy.optimize as opt
import matplotlib.pyplot as plt
from scipy.stats import poisson
from pathlib import Path

# Folder paths
BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = BASE_DIR / "report"
REPORT_DIR.mkdir(exist_ok=True)

# Section 2: Numerical MLE in Python

# Observed traffic data (number of vehicles passing in 1 minute)
traffic_data = np.array([12, 15, 10, 8, 14, 11, 13, 16, 9, 12, 11, 14, 10, 15])


def negative_log_likelihood(lam, data):
    """
    Computes the negative log-likelihood for a Poisson distribution.

    Poisson log-likelihood:
        sum(-lam + k_i*log(lam) - log(k_i!))

    Since the log(k_i!) term does not depend on lambda,
    it is treated as a constant and omitted during optimization.
    """
    lam = np.atleast_1d(lam)[0]

    if lam <= 0:
        return np.inf

    n = len(data)
    nll = n * lam - np.sum(data) * np.log(lam)
    return nll


initial_guess = [1.0]

result = opt.minimize(
    negative_log_likelihood,
    initial_guess,
    args=(traffic_data,),
    bounds=[(0.001, None)]
)

numerical_lambda = result.x[0]
analytic_lambda = np.mean(traffic_data)

print("=== Section 2: MLE Results ===")
print(f"Numerical Estimate (MLE lambda): {numerical_lambda:.6f}")
print(f"Analytical Estimate (Mean): {analytic_lambda:.6f}")

# Section 3: Model Comparison and Visualization

k_values = np.arange(0, max(traffic_data) + 6)
pmf_values = poisson.pmf(k_values, mu=analytic_lambda)

plt.figure(figsize=(10, 6))

bins = np.arange(min(traffic_data) - 0.5, max(traffic_data) + 1.5, 1)
plt.hist(
    traffic_data,
    bins=bins,
    density=True,
    alpha=0.6,
    edgecolor="black",
    label="Observed Data Histogram"
)

plt.plot(
    k_values,
    pmf_values,
    "o-",
    linewidth=2,
    label=f"Poisson PMF (λ = {analytic_lambda:.2f})"
)

plt.xlabel("Number of vehicles passing in 1 minute")
plt.ylabel("Probability / Normalized frequency")
plt.title("Traffic Data Histogram and Poisson PMF Comparison")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(REPORT_DIR / "figure1_histogram_pmf.png", dpi=300, bbox_inches="tight")
plt.close()

# Section 4: Outlier Analysis

traffic_with_outlier = np.append(traffic_data, 200)
lambda_with_outlier = np.mean(traffic_with_outlier)

print("\n=== Section 4: Outlier Analysis ===")
print(f"Original lambda: {analytic_lambda:.6f}")
print(f"Lambda after outlier: {lambda_with_outlier:.6f}")

k_values_outlier = np.arange(0, int(lambda_with_outlier + 4 * np.sqrt(lambda_with_outlier)) + 1)
pmf_outlier = poisson.pmf(k_values_outlier, mu=lambda_with_outlier)

plt.figure(figsize=(10, 6))

bins_outlier = np.arange(min(traffic_with_outlier) - 0.5, max(traffic_with_outlier) + 5, 5)
plt.hist(
    traffic_with_outlier,
    bins=bins_outlier,
    density=True,
    alpha=0.6,
    edgecolor="black",
    label="Histogram with Outlier"
)

plt.plot(
    k_values_outlier,
    pmf_outlier,
    "o-",
    linewidth=2,
    label=f"Poisson PMF (λ = {lambda_with_outlier:.2f})"
)

plt.xlabel("Number of vehicles passing in 1 minute")
plt.ylabel("Probability / Normalized frequency")
plt.title("Histogram and Poisson PMF After Adding an Outlier")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(REPORT_DIR / "figure2_outlier_analysis.png", dpi=300, bbox_inches="tight")
plt.close()

print("\nFigures saved in the report folder:")
print(f"- {REPORT_DIR / 'figure1_histogram_pmf.png'}")
print(f"- {REPORT_DIR / 'figure2_outlier_analysis.png'}")