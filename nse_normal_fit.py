"""
Fitting Normal Distribution to Daily Returns of Selected NSE Stocks
-------------------------------------------------------------------
Steps: download adjusted close prices -> log returns -> mean, std, skewness,
Pearson kurtosis -> histogram + fitted normal -> Q-Q plot -> Jarque-Bera test
-> +/-1 sigma and >3 sigma counts -> Reliance case-study numbers.

Install once:  pip install yfinance pandas numpy scipy matplotlib
Run:           python nse_normal_fit.py
Output:        tables printed in the console, CSVs and PNG figures in ./output
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# ------------------------------------------------------------------ settings
TICKERS = {
    "Reliance": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "HDFC Bank": "HDFCBANK.NS",
    "Infosys": "INFY.NS",
    "ITC": "ITC.NS",
}
START = "2021-11-29"
END = "2026-11-28"      # yfinance 'end' is exclusive, so this includes 2026-11-27
ALPHA = 0.05
OUT = "output"
os.makedirs(OUT, exist_ok=True)


# ------------------------------------------------------------ 1. data download
def download_prices():
    import yfinance as yf
    frames = {}
    for name, tk in TICKERS.items():
        df = yf.download(tk, start=START, end=END, auto_adjust=False,
                         progress=False)
        s = df["Adj Close"]
        if isinstance(s, pd.DataFrame):          # newer yfinance returns 1-col frame
            s = s.iloc[:, 0]
        frames[name] = s
    prices = pd.DataFrame(frames).dropna()       # align trading dates across stocks
    prices.to_csv(f"{OUT}/adjusted_close_prices.csv")
    return prices


# ------------------------------------------------------------- 2. log returns
def log_returns(prices):
    return np.log(prices / prices.shift(1)).dropna()   # r_t = ln(P_t / P_{t-1})


# ------------------------------------------------------ 3-4. statistics + tests
def describe(r):
    n = len(r)
    mu = r.mean()
    sigma = r.std(ddof=1)                        # sample std (n-1)
    skew = stats.skew(r)
    kurt = stats.kurtosis(r, fisher=False)       # Pearson kurtosis (normal = 3)
    jb_stat = (n / 6) * (skew ** 2 + (kurt - 3) ** 2 / 4)   # Equation (9)
    jb_p = 1 - stats.chi2.cdf(jb_stat, df=2)
    # cross-check with SciPy's built-in implementation
    jb_sp = stats.jarque_bera(r)
    inside1 = np.mean(np.abs(r - mu) <= sigma) * 100
    beyond3_days = int(np.sum(np.abs(r - mu) > 3 * sigma))
    return {
        "N": n, "Mean": mu, "Std Dev": sigma, "Skewness": skew,
        "Kurtosis (Pearson)": kurt, "Excess Kurtosis": kurt - 3,
        "JB (formula)": jb_stat, "JB (scipy)": jb_sp.statistic,
        "p-value": jb_p if jb_p > 0 else jb_sp.pvalue,
        "Decision": "Reject H0 (Non-Normal)" if jb_p <= ALPHA else "Fail to reject H0",
        "Inside +/-1 sigma (%)": inside1,
        "Beyond 3 sigma (days)": beyond3_days,
        "Beyond 3 sigma (%)": beyond3_days / n * 100,
    }


# ----------------------------------------------------------------- 5. plotting
def plot_hist_qq(returns):
    cols = len(returns.columns)
    fig, ax = plt.subplots(2, cols, figsize=(4 * cols, 7))
    for i, name in enumerate(returns.columns):
        r = returns[name]
        mu, sigma = r.mean(), r.std(ddof=1)
        x = np.linspace(r.min(), r.max(), 500)
        ax[0, i].hist(r, bins=60, density=True, color="0.6", edgecolor="white")
        ax[0, i].plot(x, stats.norm.pdf(x, mu, sigma), "r-", lw=2,
                      label=f"N({mu:.5f}, {sigma:.5f}²)")
        ax[0, i].set_title(f"{name}: histogram + fitted normal")
        ax[0, i].set_xlabel("Daily log return")
        ax[0, i].legend(fontsize=7)
        stats.probplot(r, dist="norm", plot=ax[1, i])
        ax[1, i].set_title(f"{name}: normal Q-Q plot")
    plt.tight_layout()
    plt.savefig(f"{OUT}/histograms_and_qq.png", dpi=200)
    plt.close()


def plot_summary(table):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    table["Std Dev"].plot.barh(ax=ax[0], color="0.3", title="Daily volatility (σ)")
    table["Kurtosis (Pearson)"].plot.barh(ax=ax[1], color="darkorange",
                                          title="Pearson kurtosis (normal = 3)")
    ax[1].axvline(3, color="k", ls="--")
    table["JB (formula)"].plot.barh(ax=ax[2], color="firebrick",
                                    title="Jarque-Bera (critical 5.99)")
    ax[2].axvline(5.99, color="k", ls="--")
    plt.tight_layout()
    plt.savefig(f"{OUT}/summary_bars.png", dpi=200)
    plt.close()


# ---------------------------------------------------- 6. Reliance case study
def case_study(r, name="Reliance"):
    n = len(r)
    mu, sigma = r.mean(), r.std(ddof=1)
    skew = stats.skew(r)
    kurt = stats.kurtosis(r, fisher=False)
    skew_term = (n / 6) * skew ** 2
    kurt_term = (n / 6) * (kurt - 3) ** 2 / 4
    print(f"\n--- {name} case study ---")
    print(f"mean = {mu:+.6f}   sigma = {sigma:.6f}   variance = {sigma**2:.8f}")
    print(f"peak density f(mu) = 1/(sigma*sqrt(2*pi)) = {1/(sigma*np.sqrt(2*np.pi)):.3f}")
    for k in (1, 2, 3):
        print(f"+/-{k} sigma band: [{mu-k*sigma:+.6f}, {mu+k*sigma:+.6f}]")
    jb = skew_term + kurt_term
    print(f"JB = {skew_term:.2f} (skew) + {kurt_term:.2f} (kurtosis) = {jb:.2f}"
          f"  -> kurtosis share {kurt_term/jb*100:.1f}%")


# ----------------------------------------------------------------------- main
if __name__ == "__main__":
    prices = download_prices()
    print(f"Prices: {len(prices)} rows  ({prices.index[0].date()} to {prices.index[-1].date()})")
    rets = log_returns(prices)
    print(f"Log returns: {len(rets)} per stock")

    table = pd.DataFrame({n: describe(rets[n]) for n in rets.columns}).T
    num_cols = [c for c in table.columns if c != "Decision"]
    table[num_cols] = table[num_cols].astype(float)
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print("\n", table.round(6).to_string())
    table.to_csv(f"{OUT}/descriptive_and_jb_results.csv")

    plot_hist_qq(rets)
    plot_summary(table)
    case_study(rets["Reliance"])
    print(f"\nSaved tables and figures in ./{OUT}/")
