from pathlib import Path
import sys
import numpy as np
import pandas as pd
import cvxpy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from scipy.spatial import ConvexHull, Delaunay
 
# ---------- 1. PATHS AND SETTINGS ----------
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
 
R_TARGET = 0.24
N_FRONTIER_POINTS = 50
 
FIGURES_DIR = ROOT / "outputs" / "figures"
RESULTS_DIR = ROOT / "outputs" / "results"
 
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
 
# ---------- 2. LOAD DATA ----------
 
def load_data():
    from data_prep import load_portfolio_data
    _, _, mu, sigma, assets = load_portfolio_data()
    return (list(assets), np.asarray(mu, dtype=float), np.asarray(sigma, dtype=float))
 
# ---------- 3. FINANCIAL MODEL ----------
 
def solve_min_variance(mu, sigma, target_return=None):
    n = len(mu)
    # Decision variables: portfolio weights
    w = cp.Variable(n)
    # Objective: minimize portfolio variance
    objective = cp.Minimize(cp.quad_form(w, cp.psd_wrap(sigma)))
    # Constraints
    constraints = [cp.sum(w) == 1, w >= 0]
    if target_return is not None:
        constraints.append(mu @ w >= target_return)
    # Build optimization problem
    problem = cp.Problem(objective, constraints)
    # Check DCP
    if not problem.is_dcp():
        raise ValueError("The optimization problem is not DCP.")
    # Solve
    problem.solve()
    if problem.status not in ["optimal", "optimal_inaccurate"]:
        raise ValueError(f"Solver status: {problem.status}")
    weights = np.maximum(w.value, 0)
    weights = weights / weights.sum()
    portfolio_return = float(mu @ weights)
    portfolio_volatility = float(np.sqrt(weights @ sigma @ weights))
    return weights, portfolio_return, portfolio_volatility
 
# ---------- 4. CONVEXITY CHECK ----------
 
def check_convexity(mu, sigma, target_return):
    rng = np.random.default_rng(42)
    n = len(mu)
    tol = 1e-8
    print("\n========== CONVEXITY CHECK ==========")
    # A. Mathematical test: Hessian of f(w) = w' Sigma w
    #    gradient = 2 Sigma w, Hessian = 2 Sigma
    #    f is convex  <=>  Hessian is PSD (all eigenvalues >= 0)
    print("\n--- A. Hessian test ---")
    is_symmetric = np.allclose(sigma, sigma.T, atol=tol)
    print("Covariance matrix is symmetric:", is_symmetric)
    # Remove tiny numerical asymmetry before computing eigenvalues
    sigma_sym = (sigma + sigma.T) / 2
    hessian = 2 * sigma_sym
    eigenvalues = np.linalg.eigvalsh(hessian)
    is_psd = eigenvalues.min() >= -tol
    is_strictly_convex = eigenvalues.min() > tol
 
    print("Minimum Hessian eigenvalue:", eigenvalues.min())
    print("Hessian is PSD (objective is convex):", is_psd)
    print("Strictly convex eigenvalues_min > 0:", is_strictly_convex)

    print("\n--- B. CVXPY / DCP test ---")
    w = cp.Variable(n)
    objective = cp.quad_form(w, cp.psd_wrap(sigma_sym))
    test_problem = cp.Problem(cp.Minimize(objective), [cp.sum(w) == 1, w >= 0, mu @ w >= target_return])
    cvxpy_convex = objective.is_convex()
    cvxpy_dcp = test_problem.is_dcp()
    print("CVXPY objective is convex:", cvxpy_convex)
    print("CVXPY DCP check (full problem):", cvxpy_dcp)

    print("\n--- C. Convex hull test (feasible set) ---")
    # 1) random portfolios (weights >= 0 and sum = 1 by construction)
    candidates = rng.dirichlet(np.ones(n), size=100000)
    # 2) keep only the feasible ones (return >= target)
    feasible = candidates[candidates @ mu >= target_return]
    if n < 3:
        print("Skipped: at least 3 assets are required.")
        hull_violations = 0
    elif len(feasible) < n + 1:
        print("Skipped: not enough feasible points to build the hull.")
        hull_violations = 0
    else:
        # 3) drop the last coordinate (it is determined by sum = 1)
        feasible_coordinates = feasible[:, :-1]
        # 4) convex hull of the feasible points, keep only its vertices
        hull = ConvexHull(feasible_coordinates)
        hull_vertices = feasible_coordinates[hull.vertices]
        # 5) Delaunay triangulation: fast "is this point inside the hull?" test
        triangulation = Delaunay(hull_vertices)
        # 6) fresh random test points, keep those inside the hull
        test_points = rng.dirichlet(np.ones(n), size=60000)
        inside_mask = triangulation.find_simplex(test_points[:, :-1]) >= 0
        points_inside = test_points[inside_mask]
        # 7) inside the hull but return < target  ->  violation
        hull_violations = int(np.sum(points_inside @ mu < target_return - tol))
        print("Feasible points:", len(feasible))
        print("Hull vertices:", len(hull.vertices))
        print("Test points inside hull:", len(points_inside))
        print("Infeasible points inside hull:", hull_violations)
        print("Convex hull test passed (feasible set is convex):", hull_violations == 0)
    # ---------------------------------------------------------
    # Final decision
    # ---------------------------------------------------------
    print("\n--- Summary ---")
    all_passed = is_psd and cvxpy_convex and cvxpy_dcp and hull_violations == 0
    print("Stage 1 problem is convex:", all_passed)
    if not all_passed:
        raise ValueError("Convexity check failed.")
 
# ---------- 5. EFFICIENT FRONTIER ----------
 
def efficient_frontier(mu, sigma, n_points=50):
    # Minimum variance portfolio without a target return
    _, min_return, _ = solve_min_variance(mu, sigma)
    targets = np.linspace(min_return, mu.max() - 0.0001, n_points)
    results = []
    for target in targets:
        try:
            weights, ret, vol = solve_min_variance(mu, sigma, target)
            results.append((target, ret, vol, weights))
        except ValueError:
            continue
    return results
 
def plot_efficient_frontier(
    assets, mu, sigma, frontier, optimal_return, optimal_volatility
):
    plt.figure(figsize=(9, 6))
    frontier_vol = [item[2] for item in frontier]
    frontier_ret = [item[1] for item in frontier]
    # Efficient frontier
    plt.plot(frontier_vol, frontier_ret, color="blue", linewidth=2, label="Efficient Frontier")
    # Individual stocks
    stock_vol = np.sqrt(np.diag(sigma))
    plt.scatter(stock_vol, mu, color="gray", label="Individual Stocks")
    for asset, vol, ret in zip(assets, stock_vol, mu):
        plt.annotate(asset, (vol, ret), xytext=(5, 5), textcoords="offset points")
    # Optimal portfolio
    plt.scatter(optimal_volatility, optimal_return, color="red", s=100, label="Optimal Portfolio", zorder=5)
    plt.xlabel("Annualized Volatility")
    plt.ylabel("Annualized Expected Return")
    plt.title("Stage 1 - Efficient Frontier")
    plt.gca().xaxis.set_major_formatter(PercentFormatter(1))
    plt.gca().yaxis.set_major_formatter(PercentFormatter(1))
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "stage1_efficient_frontier.png", dpi=150)
    plt.close()
 
# ---------- 6. OPTIMAL WEIGHTS DISTRIBUTION ----------
 
def plot_optimal_weights(assets, weights):
    plt.figure(figsize=(8, 5))
    bars = plt.bar(assets, weights, color="steelblue")
    plt.title("Stage 1 - Optimal Portfolio Weights")
    plt.xlabel("Assets")
    plt.ylabel("Portfolio Weight")
    plt.gca().yaxis.set_major_formatter(PercentFormatter(1))
    # Show percentage above each bar
    for bar, weight in zip(bars, weights):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{weight:.1%}", ha="center", va="bottom")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "stage1_optimal_weights.png", dpi=150)
    plt.close()
 
# ---------- 7. OBJECTIVE FUNCTION VISUALIZATION ----------
 
def plot_objective_function(
    assets, mu, sigma, base_weights, target_return
):
    # Use AAPL and GOOGL as the two plotted variables
    i = assets.index("AAPL")
    j = assets.index("GOOGL")
    # AMZN will be adjusted to keep total weights = 1
    k = assets.index("AMZN")
    x_values = np.linspace(0, 0.8, 60)
    y_values = np.linspace(0, 0.8, 60)
    X, Y = np.meshgrid(x_values, y_values)
    Z = np.full(X.shape, np.nan)
    for row in range(X.shape[0]):
        for col in range(X.shape[1]):
            weights = base_weights.copy()
            weights[i] = X[row, col]
            weights[j] = Y[row, col]
            # Adjust AMZN to keep the sum of weights equal to 1
            weights[k] = (1 - weights.sum() + base_weights[k])
            # Check feasibility
            if weights[k] < 0:
                continue
            if np.any(weights < 0):
                continue
            portfolio_return = mu @ weights
            if portfolio_return < target_return:
                continue
            # Objective function: portfolio variance
            Z[row, col] = weights @ sigma @ weights
    valid = np.isfinite(Z)
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_trisurf(X[valid], Y[valid], Z[valid], cmap="viridis", edgecolor="none", alpha=0.85)
    ax.set_xlabel("AAPL Weight")
    ax.set_ylabel("GOOGL Weight")
    ax.set_zlabel("Portfolio Variance")
    ax.set_title("Stage 1 - Convex Objective Function (AAPL vs GOOGL)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "stage1_objective_function.png", dpi=150)
    plt.close()
 
# ---------- 8. CONVEX HULL VISUALIZATION ----------
 
def plot_convex_hull(mu, assets, target_return):
    np.random.seed(42)
    # Generate random portfolios
    random_weights = np.random.dirichlet(np.ones(len(assets)), size=100000)
    # Calculate their expected returns
    portfolio_returns = random_weights @ mu
    # Keep only portfolios satisfying the constraints
    feasible_weights = random_weights[portfolio_returns >= target_return]
    if len(feasible_weights) < 3:
        print("Not enough feasible portfolios for Convex Hull.")
        return
    # Project feasible portfolios onto AAPL and GOOGL weights
    i = assets.index("AAPL")
    j = assets.index("GOOGL")
    points = feasible_weights[:, [i, j]]
    # Calculate convex hull
    hull = ConvexHull(points)
    plt.figure(figsize=(8, 6))
    plt.scatter(points[:, 0], points[:, 1], s=5, alpha=0.2, label="Feasible Portfolios")
    # Draw the convex hull boundary
    hull_points = points[hull.vertices]
    hull_points = np.vstack([hull_points, hull_points[0]])
    plt.plot(hull_points[:, 0], hull_points[:, 1], "r-", linewidth=2, label="Convex Hull")
    plt.xlabel("AAPL Weight")
    plt.ylabel("GOOGL Weight")
    plt.title("Stage 1 - Convex Hull of Feasible Portfolios (AAPL vs GOOGL)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "stage1_convex_hull.png", dpi=150)
    plt.close()
 
# ---------- 9. MAIN ----------
 
def main():
    assets, mu, sigma = load_data()
    print("\n========== STAGE 1 ==========")
    print("Assets:", assets)
    print("Target Return:", f"{R_TARGET:.2%}")
    # Convexity proof
    check_convexity(mu, sigma, R_TARGET)
    # Solve the original problem
    weights, portfolio_return, portfolio_volatility = (solve_min_variance(mu, sigma, R_TARGET))
    print("\n========== OPTIMAL PORTFOLIO ==========")
    print(f"Expected Return: {portfolio_return:.4%}")
    print(f"Portfolio Volatility: {portfolio_volatility:.4%}")
    print("\nOptimal Weights:")
    for asset, weight in zip(assets, weights):
        print(f"{asset}: {weight:.2%}")
    # Efficient Frontier
    frontier = efficient_frontier(mu, sigma, N_FRONTIER_POINTS)
    # Save results
    records = []
    for target, ret, vol, frontier_weights in frontier:
        row = {"type": "frontier", "target_return": target, "actual_return": ret, "variance": vol ** 2, "risk": vol}
        for asset, weight in zip(assets, frontier_weights):
            row[f"w_{asset}"] = weight
        records.append(row)
    # Add optimal portfolio
    optimal_row = {
        "type": "benchmark_0.24",
        "target_return": R_TARGET,
        "actual_return": portfolio_return,
        "variance": portfolio_volatility ** 2,
        "risk": portfolio_volatility
    }
    for asset, weight in zip(assets, weights):
        optimal_row[f"w_{asset}"] = weight
    records.append(optimal_row)
    # Save CSV
    columns = ["type", "target_return", "actual_return", "variance", "risk"] + [f"w_{asset}" for asset in assets]
    pd.DataFrame(records, columns=columns).to_csv(RESULTS_DIR / "stage1_results.csv", index=False)
    # Generate visualizations
    plot_efficient_frontier(assets, mu, sigma, frontier, portfolio_return, portfolio_volatility)
    plot_optimal_weights(assets, weights)
    plot_objective_function(assets, mu, sigma, weights, R_TARGET)
    plot_convex_hull(mu, assets, R_TARGET)
    print("\n========== DONE ==========")
    print("Results saved in outputs/results/")
    print("Figures saved in outputs/figures/")
 
if __name__ == "__main__":
    main()