from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

TRADING_DAYS = 252  # عدد أيام التداول في السنة لتحويل العائد والمخاطرة لسنوي

# تحديد المسار الرئيسي للمشروع تلقائياً عشان الكود يشتغل من أي مكان
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = PROJECT_ROOT / "data" / "faang_stocks.csv"
DEFAULT_FIG_DIR = PROJECT_ROOT / "outputs" / "figures"


def load_portfolio_data(csv_path=DEFAULT_CSV):
    """
    يقرأ أسعار الأسهم ويحسب:
    - prices: DataFrame الأسعار
    - returns: DataFrame العوائد اليومية
    - mu_annual: متجه متوسط العائد السنوي (نسب عشرية، مثلاً 0.25 يعني 25%)
    - sigma_annual: مصفوفة التباين السنوية (PSD)
    - assets: أسماء الأسهم
    """
    path = Path(csv_path)
    assert path.exists(), f"ملف الداتا غير موجود في المسار: {path.resolve()}"

    df = pd.read_csv(path)

    # توحيد عمود التاريخ لو اسمه Date أو date
    date_col = "Date" if "Date" in df.columns else "date"
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).set_index(date_col)

    # الاحتفاظ بأعمدة أسعار الأسهم الرقمية فقط
    price_cols = [
        c for c in df.columns
        if c.lower() != "volume" and pd.api.types.is_numeric_dtype(df[c])
    ]
    prices = df[price_cols].dropna()

    returns = prices.pct_change().dropna()
    mu_annual = (returns.mean() * TRADING_DAYS).values
    sigma_annual = (returns.cov() * TRADING_DAYS).values

    return prices, returns, mu_annual, sigma_annual, price_cols


def plot_dataset_overview(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    save_dir=DEFAULT_FIG_DIR,
):
    """يرسم سلوك الأسعار (Normalized) ومصفوفة الارتباط بين الأسهم ويحفظهم."""
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Normalized Price Trends (بداية كل سهم من 100 لمقارنة عادلة)
    norm_prices = (prices / prices.iloc[0]) * 100
    plt.figure(figsize=(11, 5.5))
    for col in norm_prices.columns:
        plt.plot(norm_prices.index, norm_prices[col], label=col, linewidth=1.8)
    plt.title("Normalized Stock Price Performance (Base = 100)", fontsize=13, fontweight="bold")
    plt.xlabel("Date")
    plt.ylabel("Normalized Price")
    plt.legend(title="Assets")
    plt.tight_layout()
    plt.savefig(out_dir / "dataset_normalized_prices.png", dpi=300)
    plt.close()

    # 2. Correlation Heatmap
    plt.figure(figsize=(7, 5.5))
    sns.heatmap(returns.corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Daily Returns Correlation Matrix", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "dataset_correlation_heatmap.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    prices, returns, mu, sigma, assets = load_portfolio_data()
    plot_dataset_overview(prices, returns)

    print("Assets:", assets)
    print("Date range:", prices.index.min().date(), "to", prices.index.max().date())
    print("Total trading days:", len(returns))
    print("Annualized Expected Returns (mu):", np.round(mu, 4))
    print("Annualized Covariance Matrix (Sigma) shape:", sigma.shape)
    print("Saved overview figures to:", DEFAULT_FIG_DIR)