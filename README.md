# Fitting Normal Distribution to Daily Returns of Selected NSE Stocks

Statistical analysis of daily logarithmic returns for five NSE-listed stocks:
Reliance Industries, Tata Consultancy Services (TCS), HDFC Bank, Infosys and ITC.

The project tests whether daily stock returns follow a normal distribution using
descriptive statistics, histograms with fitted normal curves, Q-Q plots and the
Jarque-Bera test (5% significance level).

## Authors

Satoor Haasika, Rishita Reddy K, Islavathu Varsha
Guide: Dr. Shashi Kumar, Department of CSBS,
Vallurupalli Nageswara Rao Vignana Jyothi Institute of Engineering and Technology, Hyderabad

## What the code does

1. Downloads adjusted closing prices from Yahoo Finance (2021-11-29 to 2026-11-27)
2. Computes daily log returns: r_t = ln(P_t / P_{t-1})
3. Calculates mean, standard deviation, skewness and Pearson kurtosis
4. Plots histograms with fitted normal curves and normal Q-Q plots
5. Runs the Jarque-Bera test and counts returns within +/-1 sigma and beyond 3 sigma
6. Prints a step-by-step case study for Reliance Industries

## Files

| File | Description |
|------|-------------|
| `nse_normal_fit.py` | Main script; saves figures and tables to `output/` |
| `nse_normal_fit_show.py` | Same script, but also opens the graphs on screen |
| `requirements.txt` | Python libraries needed |

## How to run

```
pip install -r requirements.txt
python nse_normal_fit.py
```

On Windows you can use `py` instead of `python`.

## Output

Created in the `output/` folder:

- `adjusted_close_prices.csv`
- `descriptive_and_jb_results.csv`
- `histograms_and_qq.png`
- `summary_bars.png`

## Key findings

- All five stocks reject normality (Jarque-Bera p < 0.0001)
- Pearson kurtosis ranges from about 6.4 to 8.1 (normal = 3), indicating fat tails
- 74.4%-76.4% of returns fall within 1 standard deviation (normal: 68.27%)
- 0.89%-1.54% of returns exceed 3 standard deviations (normal: 0.27%)

## Note

Results depend on the data Yahoo Finance returns at download time, so figures may
differ slightly if historical prices are revised. This project is for educational
purposes only and is not investment advice.
