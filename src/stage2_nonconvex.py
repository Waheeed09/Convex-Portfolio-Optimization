import sys
from pathlib import Path
import numpy as np
import pandas as pd
import cvxpy as cp
from scipy.optimize import minimize
import matplotlib.pyplot as plt

# السماح باستيراد data_prep سواء شغلت الملف من فولدر المشروع أو من جوه src
sys.path.append(str(Path(__file__).resolve().parent))
from data_prep import load_portfolio_data, PROJECT_ROOT

# ==========================================
# 1. تحميل الداتا الموحدة والثوابت
# ==========================================
prices, returns, mu, sigma, assets = load_portfolio_data()
n = len(assets)
target_return = 0.24  # العائد المستهدف الثابت (24%)

idx_aapl = assets.index("AAPL")
idx_meta = assets.index("META")
max_pair_product = 0.05  # القيد الجديد: w_AAPL * w_META <= 0.05

results_dir = PROJECT_ROOT / "outputs" / "results"
figures_dir = PROJECT_ROOT / "outputs" / "figures"
results_dir.mkdir(parents=True, exist_ok=True)
figures_dir.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. فحص الـ Convexity بـ CVXPY (DCP Check)
# ==========================================
w = cp.Variable(n)
objective = cp.Minimize(cp.quad_form(w, sigma))
constraints = [
    cp.sum(w) == 1,
    w >= 0,
    mu @ w >= target_return,
    w[idx_aapl] * w[idx_meta] <= max_pair_product,
]

prob = cp.Problem(objective, constraints)
print("Is problem DCP (Convex)?", prob.is_dcp())

try:
    prob.solve()
except cp.error.DCPError as e:
    print("CVXPY Rejected the Problem (DCPError):", e, "\n")

# ==========================================
# 3. الحل عند 24% من نقط بداية مختلفة (Local vs Global Min)
# ==========================================
def portfolio_variance(weights):
    return float(weights.T @ sigma @ weights)

def build_constraints(ret_target):
    return [
        {"type": "eq", "fun": lambda weights: np.sum(weights) - 1.0},
        {"type": "ineq", "fun": lambda weights: (mu @ weights) - ret_target},
        {"type": "ineq", "fun": lambda weights: max_pair_product - (weights[idx_aapl] * weights[idx_meta])},
    ]

bounds = [(0.0, 1.0) for _ in range(n)]

w0_equal = np.ones(n) / n
w0_aapl = np.full(n, 0.05); w0_aapl[idx_aapl] = 0.80
w0_meta = np.full(n, 0.05); w0_meta[idx_meta] = 0.80

starting_points = {
    "Equal Start": w0_equal,
    "AAPL-Heavy Start": w0_aapl,
    "META-Heavy Start": w0_meta,
}

print("--- Multi-Start Check at Target Return = 24% ---")
benchmark_solutions = []

for label, w0 in starting_points.items():
    res = minimize(portfolio_variance, w0, method="SLSQP", bounds=bounds, constraints=build_constraints(target_return))
    if res.success:
        w_opt = res.x
        var_opt = res.fun
        risk_opt = np.sqrt(var_opt)
        ret_opt = float(mu @ w_opt)
        benchmark_solutions.append((label, w_opt, var_opt, risk_opt, ret_opt))
        print(f"{label:18s} -> Return: {ret_opt:.4f} | Risk: {risk_opt:.4f} | Weights: {np.round(w_opt, 3)}")

best_label, best_w, best_var, best_risk, best_ret = min(benchmark_solutions, key=lambda x: x[2])
print(f"\nBest Solution at 24% ({best_label}): Risk = {best_risk:.4f}\n")

# ==========================================
# 4. حساب منحنى المخاطرة والعائد (Risk-Return Curve) وحفظ CSV
# ==========================================
target_grid = np.linspace(0.19, 0.29, 25)
rows = []

for r_target in target_grid:
    # نجرب نقطتين بداية ونختار الأقل مخاطرة لضمان أفضل منحنى ممكن
    candidates = []
    for w0 in [w0_aapl, w0_meta]:
        res = minimize(portfolio_variance, w0, method="SLSQP", bounds=bounds, constraints=build_constraints(r_target))
        if res.success:
            candidates.append(res)

    if candidates:
        best_res = min(candidates, key=lambda r: r.fun)
        w_opt = best_res.x
        var_opt = float(best_res.fun)
        risk_opt = float(np.sqrt(var_opt))
        ret_opt = float(mu @ w_opt)

        row = {
            "target_return": round(float(r_target), 6),
            "actual_return": round(ret_opt, 6),
            "variance": round(var_opt, 6),
            "risk": round(risk_opt, 6),
        }
        for asset, weight in zip(assets, w_opt):
            row[f"w_{asset}"] = round(float(weight), 6)
        rows.append(row)

df_stage2 = pd.DataFrame(rows)
csv_out = results_dir / "stage2_results.csv"
df_stage2.to_csv(csv_out, index=False)
print("Saved results CSV to:", csv_out)

# ==========================================
# 5. الرسومات (Matplotlib)
# ==========================================
# الرسمة 1: منحنى المخاطرة والعائد + نقط الـ Local vs Global Min عند 24%
plt.figure(figsize=(9, 5.5))
plt.plot(df_stage2["risk"], df_stage2["actual_return"], "o-", color="#d95f02", linewidth=2, label="Stage 2 Non-Convex Frontier")

for label, _, _, rsk, ret in benchmark_solutions:
    plt.scatter(rsk, ret, s=110, zorder=5, label=f"24% Target ({label})")

plt.title("Stage 2 (Non-Convex): Risk-Return Tradeoff & Local Minima", fontsize=12, fontweight="bold")
plt.xlabel("Portfolio Risk (Annualized Volatility)")
plt.ylabel("Expected Annual Return")
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig(figures_dir / "stage2_nonconvex_frontier.png", dpi=300)
plt.close()

# الرسمة 2: توزيع الأوزان المثلى عند العائد المستهدف 24%
plt.figure(figsize=(8, 4.8))
bars = plt.bar(assets, best_w * 100, color=["#1b9e77", "#7570b3", "#e7298a", "#66a61e", "#e6ab02"])
plt.title(f"Stage 2 Optimal Allocation at {target_return:.0%} Return (w_AAPL * w_META <= 0.05)", fontsize=11, fontweight="bold")
plt.ylabel("Portfolio Weight (%)")
plt.ylim(0, max(best_w * 100) + 12)
for bar in bars:
    h = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", fontsize=10)
plt.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(figures_dir / "stage2_weights_allocation.png", dpi=300)
plt.close()

print("Saved Stage 2 figures to:", figures_dir)