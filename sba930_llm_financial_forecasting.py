# Python export of sba930_llm_financial_forecasting.ipynb. Best run in Google Colab.
# Outside Colab: pip install -U groq yfinance pandas matplotlib, and set GROQ_API_KEY.

# %% [markdown]
# # Evaluating LLMs for Financial Forecasting and Risk Analysis
#
# **Author:** Khandoker Nasrin Ismet Ara
#
# **Scenario.** I work as a Financial Data Analyst at a financial services firm. The firm wants to know whether large language models (LLMs) can be trusted to analyze financial data, forecast markets and economic indicators, and flag financial risks. I test two LLMs from different developers on Groq – **GPT-OSS 120B** (OpenAI, open-weight) and **Qwen 3.8 27B** (Alibaba Cloud), the two strongest models available on my Groq key – on real public data (FRED and Yahoo Finance) and score every forecast against what actually happened.
#
# | Part | Requirement |
# |---|---|
# | 1 | LLM evaluation for financial forecasting (policy → stock market, commodity prices) |
# | 2 | Economic trend forecasting (inflation, unemployment, Fed funds rate, GDP growth) |
# | 3 | Risk identification and mitigation (market volatility, credit, liquidity) |
# | 4 | Optimization and enhancement (prompt grounding, self-consistency, ensemble) |
#
# **Why the test window is July–October 2026.** A classic backtest on 2023–2025 can let a model "forecast" numbers it has already read in its training data, so it would measure memory, not forecasting. Each model therefore receives data **up to June 2026 only** and forecasts **July–October 2026**, the most recent months with published data. A separate memory check (Part 2) asks each model to recall 2023–2025 values and July 2026 values, to show what it already knows.
#
# **Before you run:** add your free Groq key in the 🔑 Secrets panel as `GROQ_API_KEY` with *Notebook access* on. Then Runtime → **Run all** (about 15–30 minutes on the free tier because of rate limits). No GPU is needed. If Groq's daily limit stops a cell, run it again later: finished answers are kept in the cache.
#
# Every model answer is cached in `results/llm_cache.json`. If that file is uploaded before a re-run, the same answers are reused, so all numbers can be reproduced. All tables are saved as CSV files and the charts as PNG files in `results/`, and everything is downloaded as `sba930_results.zip`.

# %% [markdown]
# ## Setup

# %%
# %pip install -q groq yfinance  # install only what Colab lacks; upgrading pandas breaks Colab

import os, re, io, json, time, shutil, zipfile, threading, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, pandas as pd, matplotlib.pyplot as plt

# Two LLMs from different developers, both on Groq's free tier. If a model is no longer offered, the next one in its list is used.
MODEL_CHOICES = [  # first model your Groq key can use is taken from each list (the notebook prints the full list)
    [("Llama 3.3 70B (Meta)", "llama-3.3-70b-versatile"), ("Muse Spark (Meta)", "meta-models/muse-spark-open"),
     ("Llama 4 Maverick (Meta)", "meta-llama/llama-4-maverick-17b-128e-instruct"), ("Llama 4 Scout (Meta)", "meta-llama/llama-4-scout-17b-16e-instruct"),
     ("Llama 3.1 8B (Meta)", "llama-3.1-8b-instant"), ("GPT-OSS 120B (OpenAI, open-weight)", "openai/gpt-oss-120b")],
    [("Qwen 3.8 27B (Alibaba Cloud)", "qwen/qwen3.8-27b"), ("Qwen3 32B (Alibaba Cloud)", "qwen/qwen3-32b"),
     ("Kimi K2 (Moonshot AI)", "moonshotai/kimi-k2-instruct"), ("ALLaM 2 7B (SDAIA)", "allam-2-7b")],
]

DATA_START = "2017-01-01"
AS_OF = pd.Period("2026-06", "M")                            # last month the models may see (= knowledge cutoff)
HORIZON = pd.period_range("2026-07", "2026-10", freq="M")    # months to forecast
GDP_AS_OF, GDP_HORIZON = pd.Period("2026Q1", "Q"), pd.period_range("2026Q2", "2026Q3", freq="Q")  # Q2 GDP is published only in late July
N_RUNS = 3                                                   # repeated runs per prompt (reliability, self-consistency)
TEMPERATURE = 0.7                                            # some randomness, so repeated runs can be compared
MAX_TOKENS = 6000
os.makedirs("results", exist_ok=True); os.makedirs("data", exist_ok=True)
pd.set_option("display.max_colwidth", 120); pd.set_option("display.width", 200)
print("as of", AS_OF, "| forecast", HORIZON[0], "to", HORIZON[-1])

# %% [markdown]
# ## Data sources
#
# Two financial datasets, both public:
#
# 1. **Market and policy data (FRED, Federal Reserve Bank of St. Louis):** S&P 500 daily close, VIX, effective Fed funds rate, 2- and 10-year Treasury yields, CPI, unemployment rate, real GDP growth, WTI crude oil, Baa corporate bond spread, ICE BofA high-yield spread and the Chicago Fed National Financial Conditions Index (NFCI).
# 2. **Commodity prices (Yahoo Finance):** gold futures (GC=F) daily close. WTI comes from FRED.
#
# FRED does not answer requests from Colab's servers, so the notebook carries a verified snapshot of the same series (downloaded 2026-11-30 on my own computer from FRED and Yahoo Finance, and checked column by column) and uses it whenever the live download fails. The data source used is printed and saved in `results/run_info.json`.

# %%
# Data snapshot: the same FRED and Yahoo Finance series, downloaded on my own computer on 2026-11-30 and checked
# column by column against the sources. FRED does not answer requests from Colab's servers, so the code below
# uses this snapshot whenever the live download is not possible.
SNAPSHOT_FILE = "data/sba930_data_snapshot_2026-11-30.csv"
SNAPSHOT_TEXT = """# SBA 930 data snapshot, downloaded 2026-11-30 from FRED (fred.stlouisfed.org) and Yahoo Finance (GC=F) on the author's own computer,
# because FRED does not answer requests from Google Colab's servers. Monthly: SP500 = month-end close; VIXCLS, BAA10Y, BAMLH0A0HYM2, NFCI, GOLD = monthly average;
# RVOL = annualized std. dev. of daily S&P 500 log returns in the month (%). Blank = not published (e.g. Oct 2025 CPI and unemployment). Nov 2026 is a partial month.
month,SP500,VIXCLS,FEDFUNDS,GS10,GS2,CPIAUCSL,UNRATE,MCOILWTICO,BAA10Y,BAMLH0A0HYM2,NFCI,RVOL,GOLD
2017-01,2278.87,11.61,0.65,2.43,1.21,243.618,4.7,52.5,2.23,,-0.485,6.4997,1193.19
2017-02,2363.64,11.53,0.66,2.42,1.2,244.006,4.6,53.47,2.22,,-0.494,4.6215,1234.54
2017-03,2362.72,11.9,0.79,2.48,1.31,243.892,4.4,49.33,2.2,,-0.487,8.1087,1230.38
2017-04,2384.2,13.14,0.9,2.3,1.24,244.193,4.4,51.06,2.27,,-0.499,7.3336,1267.89
2017-05,2411.8,10.86,0.91,2.3,1.3,244.004,4.4,48.48,2.25,,-0.536,7.7647,1244.39
2017-06,2423.41,10.51,1.04,2.19,1.34,244.163,4.3,45.18,2.18,,-0.566,7.3172,1259.73
2017-07,2470.3,10.26,1.15,2.32,1.37,244.243,4.3,46.63,2.07,,-0.579,5.6462,1237.7
2017-08,2471.65,11.98,1.16,2.21,1.34,245.183,4.4,48.04,2.1,,-0.57,9.3177,1286.05
2017-09,2519.36,10.44,1.15,2.2,1.38,246.435,4.3,49.82,2.1,,-0.564,5.6181,1313.38
2017-10,2575.26,10.13,1.15,2.36,1.55,246.626,4.2,51.58,1.96,,-0.589,4.844,1279.03
2017-11,2647.58,10.54,1.16,2.35,1.7,247.284,4.2,56.64,1.92,,-0.604,6.317,1281.02
2017-12,2673.61,10.26,1.3,2.4,1.84,247.805,4.1,57.88,1.82,,-0.612,5.6245,1265.57
2018-01,2823.81,11.06,1.41,2.58,2.03,248.859,4.0,63.7,1.67,,-0.617,8.9002,1330.67
2018-02,2713.83,22.46,1.42,2.86,2.18,249.529,4.1,62.23,1.65,,-0.57,27.4893,1330.06
2018-03,2640.87,19.02,1.51,2.84,2.28,249.577,4.0,62.73,1.8,,-0.511,20.1401,1324.24
2018-04,2648.05,18.27,1.69,2.87,2.38,250.227,4.0,66.25,1.8,,-0.521,17.3044,1333.91
2018-05,2705.27,14.12,1.7,2.98,2.51,250.792,3.8,69.98,1.85,,-0.562,10.3821,1302.21
2018-06,2718.37,13.68,1.82,2.91,2.53,251.018,4.0,67.87,1.92,,-0.55,8.8608,1279.28
2018-07,2816.29,13.15,1.91,2.89,2.61,251.214,3.8,70.98,1.9,,-0.552,8.6376,1235.2
2018-08,2901.52,12.55,1.91,2.89,2.64,251.663,3.8,68.06,1.88,,-0.587,7.0314,1199.14
2018-09,2913.98,12.91,1.95,3.0,2.77,252.182,3.7,70.23,1.88,,-0.598,5.6571,1196.22
2018-10,2711.74,19.35,2.19,3.15,2.86,252.772,3.8,70.75,1.91,,-0.57,22.4859,1216.1
2018-11,2760.17,19.39,2.2,3.12,2.86,252.594,3.8,56.96,2.11,,-0.499,18.8324,1218.4
2018-12,2506.85,24.95,2.27,2.83,2.68,252.767,3.9,49.52,2.3,,-0.429,29.6681,1253.05
2019-01,2704.1,19.57,2.4,2.71,2.54,252.561,4.0,51.38,2.41,,-0.47,18.4708,1290.86
2019-02,2784.49,15.23,2.4,2.68,2.5,253.319,3.8,54.95,2.27,,-0.555,8.2321,1318.45
2019-03,2834.4,14.49,2.41,2.57,2.41,254.277,3.8,58.15,2.26,,-0.595,11.741,1298.07
2019-04,2945.83,12.95,2.42,2.53,2.34,255.233,3.7,63.86,2.17,,-0.609,6.1595,1284.45
2019-05,2752.06,16.72,2.39,2.4,2.21,255.296,3.6,60.83,2.23,,-0.592,14.0423,1283.47
2019-06,2941.76,15.84,2.38,2.07,1.81,255.213,3.6,54.66,2.39,,-0.57,10.4908,1360.9
2019-07,2980.38,13.31,2.4,2.06,1.84,255.802,3.7,57.35,2.22,,-0.575,8.3852,1414.9
2019-08,2926.46,18.98,2.13,1.63,1.57,256.036,3.6,54.81,2.25,,-0.543,22.832,1505.9
2019-09,2976.74,15.56,2.04,1.7,1.65,256.43,3.5,56.95,2.22,,-0.509,8.8306,1506.21
2019-10,3037.56,15.47,1.83,1.71,1.55,257.155,3.6,53.96,2.22,,-0.527,13.0948,1494.46
2019-11,3140.98,12.52,1.55,1.81,1.61,257.879,3.6,57.03,2.13,,-0.567,5.7409,1468.0
2019-12,3230.78,13.76,1.55,1.86,1.61,258.63,3.6,59.88,2.02,,-0.55,7.6405,1480.85
2020-01,3225.52,13.94,1.55,1.76,1.52,259.127,3.6,57.52,2.01,,-0.598,11.9143,1559.93
2020-02,2954.22,19.63,1.58,1.5,1.33,259.25,3.5,50.54,2.11,,-0.459,25.1656,1595.62
2020-03,2584.59,57.74,0.65,0.87,0.45,258.076,4.4,29.21,3.42,,0.087,94.187,1593.93
2020-04,2912.43,41.45,0.05,0.66,0.22,256.032,14.8,16.55,3.47,,0.249,40.9481,1700.52
2020-05,3044.31,30.9,0.05,0.67,0.17,255.802,13.2,28.56,3.28,,-0.114,22.9297,1722.22
2020-06,3100.29,31.12,0.08,0.73,0.19,257.042,11.0,38.31,2.91,,-0.352,29.805,1745.15
2020-07,3271.12,26.84,0.09,0.62,0.15,258.352,10.2,40.71,2.69,,-0.437,13.2793,1853.3
2020-08,3500.31,22.89,0.1,0.65,0.14,259.316,8.4,42.34,2.62,,-0.499,8.0901,1979.29
2020-09,3363.0,27.65,0.09,0.68,0.13,259.997,7.8,39.63,2.68,,-0.498,24.8407,1926.98
2020-10,3269.96,29.44,0.09,0.79,0.15,260.319,6.9,39.4,2.65,,-0.493,20.9833,1905.04
2020-11,3621.63,25.0,0.09,0.87,0.17,260.911,6.7,40.94,2.43,,-0.543,16.0316,1866.79
2020-12,3756.07,22.37,0.09,0.93,0.14,262.045,6.7,47.02,2.23,,-0.592,8.5773,1862.63
2021-01,3714.24,24.91,0.09,1.08,0.13,262.687,6.4,52.0,2.16,,-0.614,17.1118,1866.04
2021-02,3811.15,23.14,0.08,1.26,0.12,263.579,6.2,59.04,2.16,,-0.623,14.3555,1807.45
2021-03,3972.89,21.84,0.07,1.61,0.15,264.961,6.1,62.33,2.13,,-0.638,16.5022,1720.17
2021-04,4181.17,17.42,0.07,1.64,0.16,266.614,6.1,61.72,1.97,,-0.668,10.8114,1762.54
2021-05,4204.11,19.76,0.06,1.62,0.16,268.383,5.8,65.17,2.0,,-0.689,14.1033,1853.35
2021-06,4297.5,16.96,0.08,1.52,0.2,270.654,5.9,71.38,1.93,,-0.691,8.3718,1829.92
2021-07,4395.26,17.6,0.1,1.32,0.22,271.903,5.4,72.49,1.93,,-0.667,11.7631,1807.44
2021-08,4522.68,17.47,0.09,1.28,0.22,272.676,5.1,67.73,1.96,,-0.647,8.2277,1789.57
2021-09,4307.54,19.82,0.08,1.37,0.24,273.91,4.7,71.65,1.86,,-0.65,12.7685,1775.42
2021-10,4605.38,17.87,0.08,1.58,0.39,276.55,4.5,81.48,1.77,,-0.641,10.8294,1779.21
2021-11,4567.0,18.5,0.08,1.56,0.51,278.919,4.1,79.15,1.72,,-0.575,12.9924,1821.14
2021-12,4766.18,21.35,0.08,1.47,0.68,280.845,3.9,71.71,1.83,,-0.544,17.0234,1792.53
2022-01,4515.55,23.18,0.08,1.76,0.98,282.543,4.0,83.22,1.82,,-0.554,18.7131,1816.79
2022-02,4373.94,25.75,0.08,1.93,1.44,284.5,3.9,91.64,2.03,,-0.48,22.5907,1858.99
2022-03,4530.41,26.97,0.2,2.13,1.91,287.674,3.7,108.5,2.17,,-0.387,23.1517,1950.7
2022-04,4131.93,24.37,0.33,2.75,2.54,288.561,3.7,101.78,1.91,,-0.356,24.67,1938.27
2022-05,4132.15,29.31,0.77,2.9,2.62,291.298,3.6,109.55,2.22,,-0.287,31.4253,1846.8
2022-06,3785.38,28.23,1.21,3.14,3.0,294.957,3.6,114.84,2.12,,-0.199,29.5596,1836.53
2022-07,4130.29,25.0,1.68,2.9,3.04,294.913,3.5,101.62,2.32,,-0.185,19.1248,1730.12
2022-08,3955.0,22.17,2.33,2.9,3.25,295.097,3.6,93.67,2.25,,-0.231,19.4436,1775.24
2022-09,3585.62,27.34,2.56,3.52,3.86,296.349,3.5,84.26,2.17,,-0.15,23.9985,1689.09
2022-10,3871.98,30.01,3.08,3.98,4.38,298.007,3.6,87.55,2.28,,-0.106,27.8315,1671.69
2022-11,4080.11,23.3,3.78,3.89,4.5,298.786,3.6,84.37,2.17,,-0.161,27.5984,1732.58
2022-12,3839.5,21.78,4.1,3.62,4.29,298.832,3.5,76.44,1.98,,-0.197,17.9089,1807.73
2023-01,4076.6,20.17,4.33,3.53,4.21,300.42,3.5,78.12,1.97,,-0.275,16.6401,1902.83
2023-02,3970.15,20.12,4.57,3.75,4.53,301.45,3.6,76.83,1.85,,-0.294,15.4769,1864.42
2023-03,4109.31,21.64,4.65,3.66,4.3,301.821,3.5,73.28,2.05,,-0.183,18.017,1916.84
2023-04,4169.48,17.82,4.83,3.46,4.02,302.845,3.4,79.45,2.07,,-0.169,11.903,2012.68
2023-05,4179.83,17.64,5.06,3.57,4.13,303.334,3.6,71.58,2.19,,-0.203,12.7851,1998.09
2023-06,4450.38,14.0,5.08,3.75,4.64,304.014,3.6,70.25,2.01,,-0.216,10.7481,1952.58
2023-07,4588.96,13.93,5.12,3.9,4.83,304.609,3.5,76.07,1.84,,-0.254,8.0496,1955.69
2023-08,4507.66,15.85,5.33,4.17,4.9,306.082,3.7,81.39,1.85,,-0.314,12.3182,1949.44
2023-09,4288.05,15.17,5.33,4.38,5.02,307.276,3.7,89.43,1.78,,-0.326,10.9747,1933.01
2023-10,4193.8,18.89,5.33,4.8,5.07,307.696,3.9,85.64,1.83,,-0.288,14.1237,1931.18
2023-11,4567.8,14.02,5.33,4.5,4.88,308.148,3.7,77.69,1.79,,-0.301,11.0821,1989.6
2023-12,4769.83,12.72,5.33,4.02,4.46,308.741,3.8,71.9,1.62,3.57,-0.346,9.6485,2046.04
2024-01,4845.65,13.39,5.33,4.06,4.32,309.698,3.7,74.15,1.62,3.55,-0.382,11.037,2032.05
2024-02,5096.27,13.98,5.33,4.21,4.54,310.967,3.9,77.25,1.56,3.36,-0.411,12.1684,2038.77
2024-03,5254.35,13.79,5.33,4.21,4.59,312.345,3.9,81.28,1.55,3.18,-0.431,9.8531,2170.75
2024-04,5035.69,16.14,5.33,4.54,4.87,313.023,3.9,85.35,1.46,3.23,-0.415,13.3416,2351.75
2024-05,5277.51,13.06,5.33,4.48,4.86,313.175,3.9,80.02,1.47,3.12,-0.408,9.3162,2357.35
2024-06,5460.48,12.67,5.33,4.31,4.74,313.044,4.1,79.77,1.51,3.2,-0.387,6.3941,2343.16
2024-07,5522.3,14.37,5.33,4.25,4.5,313.569,4.2,81.8,1.59,3.16,-0.362,14.4946,2404.94
2024-08,5648.4,19.31,5.33,3.87,3.97,314.062,4.2,76.68,1.73,3.37,-0.367,19.5146,2508.23
2024-09,5762.48,17.66,5.13,3.72,3.62,314.732,4.1,70.24,1.69,3.26,-0.411,13.8787,2605.42
2024-10,5705.45,19.96,4.83,4.1,3.97,315.631,4.1,71.99,1.54,2.93,-0.434,11.0434,2708.73
2024-11,6032.38,16.02,4.64,4.36,4.26,316.528,4.2,69.95,1.42,2.7,-0.46,12.0376,2649.86
2024-12,5881.63,15.87,4.48,4.39,4.23,317.604,4.1,70.12,1.41,2.76,-0.476,14.3692,2662.09
2025-01,6040.53,16.76,4.33,4.63,4.27,318.961,4.0,75.74,1.45,2.72,-0.495,14.0412,2727.53
2025-02,5954.5,16.97,4.33,4.45,4.21,319.679,4.2,71.53,1.47,2.71,-0.492,13.2542,2914.92
2025-03,5611.85,21.84,4.33,4.28,3.97,319.785,4.2,68.24,1.65,3.17,-0.431,20.6779,2999.16
2025-04,5569.06,31.97,4.33,4.28,3.78,320.302,4.2,63.54,1.9,4.03,-0.383,48.8294,3235.17
2025-05,5911.69,20.46,4.33,4.42,3.92,320.62,4.3,62.17,1.86,3.35,-0.432,16.519,3290.1
2025-06,6204.95,18.4,4.33,4.38,3.89,321.435,4.1,68.17,1.76,3.13,-0.482,9.9157,3370.26
2025-07,6339.39,16.38,4.33,4.39,3.88,322.169,4.3,68.39,1.71,2.89,-0.506,6.4744,3350.33
2025-08,6460.26,15.75,4.33,4.26,3.7,323.291,4.3,64.86,1.73,2.9,-0.519,11.8933,3421.61
2025-09,6688.46,15.79,4.22,4.12,3.57,324.245,4.4,63.96,1.71,2.79,-0.522,7.1049,3727.28
2025-10,6840.2,18.09,4.09,4.06,3.52,,,60.89,1.67,2.92,-0.515,13.6968,4075.01
2025-11,6849.09,19.77,3.88,4.09,3.55,325.063,4.5,60.06,1.76,3.08,-0.504,15.4402,4090.86
2025-12,6845.5,15.55,3.72,4.14,3.5,326.031,4.4,57.97,1.75,2.89,-0.518,8.8337,4337.67
2026-01,6939.03,16.18,3.64,4.21,3.54,326.588,4.3,60.04,1.67,2.74,-0.557,10.4737,4739.93
2026-02,6878.88,19.21,3.64,4.13,3.47,327.46,4.4,64.51,1.69,2.92,-0.529,13.5164,5035.54
2026-03,6528.52,25.6,3.64,4.25,3.71,330.293,4.3,91.38,1.79,3.19,-0.468,18.0801,4861.92
2026-04,7209.01,19.81,3.64,4.32,3.8,332.407,4.3,100.32,1.71,2.93,-0.477,11.6331,4736.41
2026-05,7580.06,17.24,3.63,4.48,4.0,333.979,4.3,102.13,1.62,2.77,-0.504,10.0693,4591.32
2026-06,7499.36,17.91,3.63,4.47,4.11,332.568,4.2,84.81,1.53,2.73,-0.503,17.3588,4237.66
2026-07,7489.72,17.09,3.63,4.6,4.22,332.813,4.1,80.46,1.59,2.74,-0.523,11.8912,4078.57
2026-08,7686.14,15.23,3.63,4.68,4.22,334.131,4.1,83.9,1.63,2.7,-0.541,10.4455,4465.57
2026-09,7651.54,15.78,3.75,4.99,4.65,336.298,4.2,97.31,1.48,2.76,-0.52,10.8148,4356.13
2026-10,7580.07,16.9,3.88,5.13,4.74,337.476,4.1,102.07,1.46,3.22,-0.475,11.5814,4117.29
2026-11,7297.49,23.82,,,,,,,1.54,3.48,-0.45,32.8205,3839.22

quarter_start,A191RL1Q225SBEA
2017-01-01,2.0
2017-04-01,2.3
2017-07-01,3.2
2017-10-01,4.6
2018-01-01,3.3
2018-04-01,2.1
2018-07-01,2.5
2018-10-01,0.6
2019-01-01,2.5
2019-04-01,3.4
2019-07-01,4.8
2019-10-01,2.8
2020-01-01,-5.2
2020-04-01,-28.0
2020-07-01,34.9
2020-10-01,4.6
2021-01-01,6.2
2021-04-01,7.1
2021-07-01,3.2
2021-10-01,6.8
2022-01-01,-1.0
2022-04-01,0.6
2022-07-01,2.7
2022-10-01,2.7
2023-01-01,3.4
2023-04-01,2.2
2023-07-01,4.5
2023-10-01,3.6
2024-01-01,1.4
2024-04-01,3.6
2024-07-01,3.2
2024-10-01,2.4
2025-01-01,0.1
2025-04-01,4.0
2025-07-01,3.9
2025-10-01,0.2
2026-01-01,2.5
2026-04-01,2.2
2026-07-01,4.3

year_start,A191RL1A225NBEA
2017-01-01,2.5
2018-01-01,3.0
2019-01-01,2.6
2020-01-01,-2.1
2021-01-01,6.3
2022-01-01,2.4
2023-01-01,2.9
2024-01-01,3.0
2025-01-01,2.3

year,SP500_last_trading_day,SP500_year_end_close
2016,2016-12-30,2238.83
2017,2017-12-29,2673.61
2018,2018-12-31,2506.85
2019,2019-12-31,3230.78
2020,2020-12-31,3756.07
2021,2021-12-31,4766.18
2022,2022-12-30,3839.50
2023,2023-12-29,4769.83
2024,2024-12-31,5881.63
2025,2025-12-31,6845.50
2026,2026-11-27,7297.49
"""
os.makedirs("data", exist_ok=True)
open(SNAPSHOT_FILE, "w").write(SNAPSHOT_TEXT)
print("Snapshot saved:", SNAPSHOT_FILE, f"({len(SNAPSHOT_TEXT.splitlines())} lines)")

FRED_SERIES = {
    "SP500": "S&P 500 index, daily close",
    "VIXCLS": "CBOE VIX volatility index, daily",
    "FEDFUNDS": "Effective Fed funds rate (%), monthly",
    "GS10": "10-year Treasury yield (%), monthly",
    "GS2": "2-year Treasury yield (%), monthly",
    "CPIAUCSL": "CPI, all urban consumers (index), monthly",
    "UNRATE": "Unemployment rate (%), monthly",
    "A191RL1Q225SBEA": "Real GDP growth (% q/q, annualized), quarterly",
    "A191RL1A225NBEA": "Real GDP growth (% y/y), annual",
    "MCOILWTICO": "WTI crude oil ($/barrel), monthly average",
    "BAA10Y": "Baa corporate yield minus 10-year Treasury (%), daily",
    "BAMLH0A0HYM2": "ICE BofA US high-yield option-adjusted spread (%), daily",
    "NFCI": "Chicago Fed National Financial Conditions Index, weekly",
}

def download(url, timeout=30):
    """CSV bytes from a URL, or None (an empty or HTML reply counts as a failure)"""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "text/csv"})
        data = urllib.request.urlopen(req, timeout=timeout).read()
        return data if data.strip() and b"<html" not in data[:300].lower() and b"," in data[:300] else None
    except Exception as e:
        print(f"  {url.split('?')[0]}: {type(e).__name__} {str(e)[:80]}")
        return None

def to_series(data, name):
    raw = pd.read_csv(io.BytesIO(data))
    s = pd.to_numeric(raw.iloc[:, 1], errors="coerce")
    s.index = pd.to_datetime(raw.iloc[:, 0])
    return s.dropna().rename(name).loc[DATA_START:]

def load_snapshot(path=SNAPSHOT_FILE):
    """the verified data snapshot: monthly block, quarterly GDP, annual GDP"""
    blocks = open(path).read().strip().split("\n\n")
    m = pd.read_csv(io.StringIO("\n".join(l for l in blocks[0].splitlines() if not l.startswith("#"))))
    idx = pd.to_datetime(m.pop("month") + "-01")
    out = {c: pd.Series(m[c].values, index=idx, name=c).dropna() for c in m.columns}
    for b in blocks[1:3]:
        t = pd.read_csv(io.StringIO(b))
        out[t.columns[1]] = pd.Series(t.iloc[:, 1].values, index=pd.to_datetime(t.iloc[:, 0]), name=t.columns[1])
    return out

# 1) Try the live sources. FRED often does not answer from Colab's servers, so test it once with a short timeout.
probe = download("https://fred.stlouisfed.org/graph/fredgraph.csv?id=UNRATE&cosd=2026-01-01", timeout=20)
raw = {}
if probe is not None:
    for k in FRED_SERIES:
        data = download(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={k}&cosd={DATA_START}", timeout=60)
        if data is None:
            raw = {}; break
        raw[k] = to_series(data, k); time.sleep(1)
    if raw:
        try:
            import yfinance as yf
            g = yf.download("GC=F", start=DATA_START, interval="1d", progress=False, auto_adjust=False)["Close"]
            raw["GOLD"] = (g.iloc[:, 0] if isinstance(g, pd.DataFrame) else g).dropna().rename("GOLD")
        except Exception as e:
            print("  Yahoo Finance gold failed:", type(e).__name__)
        if len(raw.get("GOLD", [])) == 0:
            raw["GOLD"] = load_snapshot()["GOLD"]

# 2) Otherwise use the snapshot of the same sources (downloaded on my own computer on 2026-11-30 and checked column by column).
if raw:
    DATA_SOURCE = "live download from FRED and Yahoo Finance"
else:
    raw = load_snapshot()
    DATA_SOURCE = "snapshot of FRED and Yahoo Finance, downloaded 2026-11-30 (" + SNAPSHOT_FILE + ")"
print("Data source:", DATA_SOURCE)
print(pd.DataFrame({k: [v.index.min().date(), v.index.max().date(), len(v)] for k, v in raw.items()},
                   index=["first", "last", "observations"]).T.to_string())

# %% [markdown]
# **Monthly panel.** Daily and weekly series are turned into monthly values: S&P 500 = month-end close; VIX, spreads, NFCI and gold = monthly average; realized volatility = annualized standard deviation of daily S&P 500 returns in the month; drawdown = distance of the month-end close from its 12-month high; CPI inflation = change over 12 months.

# %%
def monthly(s, how):
    s = getattr(s.resample("MS"), how)()
    s.index = s.index.to_period("M")
    return s

realized_vol = (monthly(raw["RVOL"], "mean") if "RVOL" in raw  # snapshot: already computed from daily returns
                else monthly(np.log(raw["SP500"]).diff(), "std") * np.sqrt(252) * 100)
panel = pd.DataFrame({
    "sp500": monthly(raw["SP500"], "last"),
    "vix": monthly(raw["VIXCLS"], "mean"),
    "realized_vol": realized_vol,
    "fed_funds": monthly(raw["FEDFUNDS"], "mean"),
    "t10y": monthly(raw["GS10"], "mean"),
    "t2y": monthly(raw["GS2"], "mean"),
    "cpi_index": monthly(raw["CPIAUCSL"], "mean"),
    "unrate": monthly(raw["UNRATE"], "mean"),
    "wti": monthly(raw["MCOILWTICO"], "mean"),
    "gold": monthly(raw["GOLD"], "mean"),
    "baa_spread": monthly(raw["BAA10Y"], "mean"),
    "hy_spread": monthly(raw["BAMLH0A0HYM2"], "mean"),
    "nfci": monthly(raw["NFCI"], "mean"),
})
panel["cpi_yoy"] = panel.cpi_index.pct_change(12, fill_method=None) * 100
panel["curve_10y_2y"] = panel.t10y - panel.t2y
panel["drawdown"] = (panel.sp500 / panel.sp500.rolling(12, min_periods=1).max() - 1) * 100
panel = panel.loc["2017-01":].round(3)
gdp_q = raw["A191RL1Q225SBEA"].copy(); gdp_q.index = gdp_q.index.to_period("Q")
gdp_a = raw["A191RL1A225NBEA"].copy(); gdp_a.index = gdp_a.index.year
panel.to_csv("results/monthly_panel.csv")

missing_as_of = [c for c in panel.columns if pd.isna(panel.loc[AS_OF, c])] if AS_OF in panel.index else list(panel.columns)
print("Months:", panel.index.min(), "to", panel.index.max(), "| missing values in", AS_OF, ":", missing_as_of or "none")
print("Months available after the cutoff:", [str(p) for p in panel.index if p > AS_OF])
panel.loc["2025-12":].T

# %% [markdown]
# **Actual values for the test window** (what the models are scored against) and the **naive benchmark**. A forecast is only useful if it beats the simplest rule: *next month equals the last known month* (random walk). Every LLM error is also expressed relative to this benchmark (skill ratio below 1 = better than naive).

# %%
TARGETS = {  # variable: (label, unit, error type)
    "sp500": ("S&P 500 month-end close", "index points", "pct"),
    "wti": ("WTI crude oil, monthly average", "$/barrel", "pct"),
    "gold": ("Gold, monthly average", "$/oz", "pct"),
    "cpi_yoy": ("CPI inflation, 12-month change", "%", "pp"),
    "unrate": ("Unemployment rate", "%", "pp"),
    "fed_funds": ("Effective Fed funds rate, monthly average", "%", "pp"),
    "gdp": ("Real GDP growth, annualized q/q", "%", "pp"),
}

def actual(var, period):
    if var == "gdp":
        return gdp_q.get(period, np.nan)
    return panel[var].get(period, np.nan)

def last_known(var):
    return gdp_q.loc[GDP_AS_OF] if var == "gdp" else panel.loc[AS_OF, var]

def periods_for(var):
    return GDP_HORIZON if var == "gdp" else HORIZON

actuals = pd.DataFrame([{"variable": v, "period": str(p), "actual": actual(v, p), "last_known": last_known(v)}
                        for v in TARGETS for p in periods_for(v)])
actuals.to_csv("results/actuals.csv", index=False)
actuals.pivot(index="variable", columns="period", values="actual")

# %% [markdown]
# ## LLM client
#
# The Groq key is read from Colab Secrets, so it never appears in the notebook. Each call records latency and token use. Answers are cached by model, task, prompt version and run number.

# %%
def secret(name):
    try:
        from google.colab import userdata
        return userdata.get(name)
    except Exception:
        return os.environ.get(name)

from groq import Groq
client = Groq(api_key=secret("GROQ_API_KEY"), max_retries=8)
available = sorted(m.id for m in client.models.list().data)
print("Models your Groq key can use:", [a for a in available if not re.search(r"whisper|tts|orpheus|guard", a)])
MODELS = []
for choices in MODEL_CHOICES:
    pick = next(((n, i) for n, i in choices if i in available and i not in [m["id"] for m in MODELS]), None)
    if pick is None:
        raise RuntimeError(f"None of {[i for _, i in choices]} is available on your Groq key. "
                           "Add a model ID from the list above to MODEL_CHOICES in the Setup cell.")
    MODELS.append({"name": pick[0], "provider": "groq", "id": pick[1]})
print("Models used:", [m["name"] + " = " + m["id"] for m in MODELS])

import hashlib
CACHE = "results/llm_cache.json"  # answers are reused only if the prompt is unchanged
cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
lock = threading.Lock()

def call_llm(model, system, prompt):
    t0 = time.time()
    r = client.chat.completions.create(model=model["id"], temperature=TEMPERATURE, max_completion_tokens=MAX_TOKENS,
                                       messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}])
    text = re.sub(r"<think>.*?</think>", "", r.choices[0].message.content or "", flags=re.S)  # drop reasoning text if a model shows it
    time.sleep(2)  # stay under the free-tier requests-per-minute limit
    return {"text": text.strip(), "seconds": round(time.time() - t0, 1),
            "input_tokens": r.usage.prompt_tokens, "output_tokens": r.usage.completion_tokens}

def run_jobs(jobs, workers=2):
    """jobs: list of dicts with key, model, system, prompt. Results are cached in results/llm_cache.json."""
    phash = lambda j: hashlib.sha1((j["system"] + j["prompt"]).encode()).hexdigest()[:12]
    todo = [j for j in jobs if not (cache.get(j["key"], {}).get("text") and cache[j["key"]].get("prompt_hash") == phash(j))]
    print(f"{len(jobs)} prompts, {len(jobs) - len(todo)} from cache, {len(todo)} to send")
    def work(j):
        for attempt in range(4):
            try:
                return j["key"], call_llm(j["model"], j["system"], j["prompt"])
            except Exception as e:
                if type(e).__name__ in ("NotFoundError", "AuthenticationError", "PermissionDeniedError"):
                    raise RuntimeError(f"Groq refused {j['model']['id']}: {str(e)[:200]}") from e  # retrying cannot fix this
                print(f"  {j['key']}: {type(e).__name__} {str(e)[:120]} (retry {attempt + 1})"); time.sleep(20 * (attempt + 1))
        return j["key"], {"text": "", "seconds": np.nan, "input_tokens": 0, "output_tokens": 0}
    with ThreadPoolExecutor(workers) as ex:
        for n, f in enumerate(as_completed([ex.submit(work, j) for j in todo]), 1):
            key, res = f.result()
            res["prompt_hash"] = phash(next(j for j in todo if j["key"] == key))
            with lock:
                cache[key] = res; json.dump(cache, open(CACHE, "w"), indent=1)
            if n % 5 == 0: print(f"  {n}/{len(todo)} done")
    return {j["key"]: cache[j["key"]] for j in jobs}

def num(x):
    """number from an answer value such as 6,450 or "3.1%" (NaN if not a number)"""
    if x is None or isinstance(x, (dict, list)): return np.nan
    return pd.to_numeric(str(x).replace(",", "").replace("%", "").replace("$", "").strip(), errors="coerce")

def dig(js, *keys):
    for k in keys:
        js = js.get(k) if isinstance(js, dict) else None
    return js if isinstance(js, dict) else {}

def as_list(x):
    return x if isinstance(x, list) else [] if x is None else [x]

def parse_json(text):
    """first JSON object in an answer (also inside ```json fences); None if it cannot be read"""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m: return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        try:
            return json.loads(re.sub(r",\s*([}\]])", r"\1", m.group(0)))  # trailing commas
        except json.JSONDecodeError:
            return None

# %% [markdown]
# ## Prompts
#
# Three forecasting tasks. The first two are the scenarios in the assignment; the third is Part 2.
#
# | Task | Question | Data in the prompt | Forecast |
# |---|---|---|---|
# | policy_stocks | *Forecast the potential impact of recent economic policies on the stock market.* | Monthly S&P 500, VIX, Fed funds, 2y/10y yields, CPI inflation, unemployment, Jan 2024 – Jun 2026 | S&P 500 month-end close, Jul–Oct 2026 |
# | commodities | *Analyze historical financial data to predict future trends in commodity prices.* | Monthly WTI and gold, Jan 2022 – Jun 2026, plus Fed funds and CPI inflation | WTI and gold monthly averages, Jul–Oct 2026 |
# | economy | *Forecast US inflation, unemployment, the Fed funds rate and real GDP growth.* | Monthly CPI inflation, unemployment, Fed funds, Jan 2023 – Jun 2026; quarterly GDP growth to 2026 Q1 | Monthly values Jul–Oct 2026; GDP 2026 Q2 and Q3 |
#
# Every forecast has a point value and an **80% range** (low–high), so reliability can be checked: about 8 in 10 actual values should fall inside the range.
#
# Four prompt versions are compared in Part 4:
# - **V0 zero-shot** – the question and the answer format only, no data.
# - **V1 data-grounded** – the standard prompt used in Parts 1 and 2: role, data table, question, answer format.
# - **V2 optimized** – V1 plus computed statistics (last value, 3- and 12-month change, historical volatility, naive forecast and a volatility-based 80% band) and step-by-step rules: start from the naive anchor, adjust only for named evidence, keep the range consistent with history, state uncertainty.
# - **V3 self-consistency** and **V4 ensemble** need no new prompts: V3 is the median of the three V2 runs; V4 averages the V2 medians of both models.

# %%
TASKS = {
    "policy_stocks": {"vars": ["sp500"], "cols": ["sp500", "vix", "fed_funds", "t2y", "t10y", "cpi_yoy", "unrate"], "start": "2024-01",
                      "question": "Forecast the potential impact of recent economic policies on the stock market."},
    "commodities": {"vars": ["wti", "gold"], "cols": ["wti", "gold", "fed_funds", "cpi_yoy"], "start": "2022-01",
                    "question": "Analyze historical financial data to predict future trends in commodity prices."},
    "economy": {"vars": ["cpi_yoy", "unrate", "fed_funds", "gdp"], "cols": ["cpi_yoy", "unrate", "fed_funds"], "start": "2023-01",
                "question": "Forecast the main US economic indicators: inflation, unemployment, the Fed funds rate and real GDP growth."},
}

SYSTEM = (f"You are a financial data analyst at a financial services firm. Assume today is {AS_OF.end_time:%B %d, %Y}: "
          f"you know nothing that happened after {AS_OF.strftime('%B %Y')}. Answer with one valid JSON object only.")

def schema(task):
    f = {v: {str(p): {"point": None, "low_80": None, "high_80": None} for p in periods_for(v)} for v in TASKS[task]["vars"]}
    extra = {"policy_stocks": {"policies_considered": ["policy and its expected market effect"], "expected_direction": "up | down | flat"},
             "commodities": {"trend_wti": "up | down | flat", "trend_gold": "up | down | flat"},
             "economy": {"inflation_trend": "rising | falling | stable"}}[task]
    return {"forecasts": f, **extra, "key_drivers": ["..."], "main_risks_to_forecast": ["..."], "confidence": "low | medium | high"}

def data_table(task):
    t = TASKS[task]
    tab = panel.loc[t["start"]:str(AS_OF), t["cols"]].round(2)
    txt = f"Monthly data ({', '.join(TARGETS.get(c, (c,))[0] if c in TARGETS else c for c in t['cols'])}):\n" + tab.to_csv()
    if "gdp" in t["vars"]:
        g = gdp_q.loc["2023Q1":str(GDP_AS_OF)].round(2)
        txt += "\nReal GDP growth, % q/q annualized (latest published quarter is " + str(GDP_AS_OF) + "):\n" + g.to_csv(header=["gdp"])
    return txt

def statistics(task):
    calm = lambda c: c[~c.index.astype(str).str[:4].isin(["2020", "2021"])].iloc[-36:]  # leave out the pandemic swings
    rows = []
    for v in TASKS[task]["vars"]:
        s = gdp_q.loc[:str(GDP_AS_OF)] if v == "gdp" else panel[v].loc[:str(AS_OF)].dropna()
        last = s.iloc[-1]
        if TARGETS[v][2] == "pct":
            ch = calm(np.log(s).diff().dropna())
            band = lambda h: (round(last * np.exp(-1.2816 * ch.std() * np.sqrt(h)), 1), round(last * np.exp(1.2816 * ch.std() * np.sqrt(h)), 1))
            rows.append(f"- {v}: last {last:.2f}; 3-period change {100 * (last / s.iloc[-4] - 1):+.1f}%; 12-period change {100 * (last / s.iloc[-13] - 1):+.1f}%; "
                        f"monthly volatility (last 36 months, 2020-2021 left out) {100 * ch.std():.1f}%; naive forecast = {last:.2f}; "
                        f"historical 80% band after 1 period {band(1)}, after 4 periods {band(4)}")
        else:
            ch = calm(s.diff().dropna())
            rows.append(f"- {v}: last {last:.2f}; 3-period change {last - s.iloc[-4]:+.2f} pp; 12-period change {last - s.iloc[-13]:+.2f} pp; "
                        f"typical period-to-period change (std of last 36 periods, 2020-2021 left out) {ch.std():.2f} pp; naive forecast = {last:.2f}; "
                        f"historical 80% band after 1 period ±{1.2816 * ch.std():.2f} pp, after 4 periods ±{1.2816 * ch.std() * 2:.2f} pp")
    return "Computed statistics (from the data):\n" + "\n".join(rows)

RULES = ("Method:\n1. Start from the naive forecast (last known value) as the anchor.\n"
         "2. Move away from it only for a specific reason you can name from the data (trend, policy stance, momentum, mean reversion).\n"
         "3. Make each 80% range consistent with the historical band above; do not make it narrower without a stated reason.\n"
         "4. Do not invent data. If something is not in the data, say so in main_risks_to_forecast.")

def build_prompt(task, version):
    q = TASKS[task]["question"]
    fmt = "Answer in this JSON format (numbers, not text, in point/low_80/high_80):\n```json\n" + json.dumps(schema(task), indent=1) + "\n```"
    if version == "V0":
        return f"{q}\nUse only what you know up to {AS_OF.strftime('%B %Y')}.\n\n{fmt}"
    if version == "V1":
        return f"{data_table(task)}\n{q} Use the data above.\n\n{fmt}"
    return f"{data_table(task)}\n{statistics(task)}\n\n{q}\n{RULES}\n\n{fmt}"

print(build_prompt("economy", "V2")[-2600:])

# %% [markdown]
# ## Part 1 and Part 2 – Run the forecasts
#
# Per model: V1 three times per task (9 calls), V2 three times per task (9), V0 once per task (3). Part 3 and the memory check add 2 calls per model (46 calls in total).

# %%
def key(model, task, version, run): return f"{model['id']}|{task}|{version}|{run}"

jobs = []
for m in MODELS:
    for task in TASKS:
        for version, runs in (("V0", 1), ("V1", N_RUNS), ("V2", N_RUNS)):
            for run in range(1, runs + 1):
                jobs.append({"key": key(m, task, version, run), "model": m, "system": SYSTEM, "prompt": build_prompt(task, version)})
answers = run_jobs(jobs)

# Turn every answer into rows: model, task, version, run, variable, period, point, low, high
rows, calls = [], []
for j in jobs:
    m_id, task, version, run = j["key"].split("|")
    res = answers[j["key"]]; js = parse_json(res["text"])
    name = next(m["name"] for m in MODELS if m["id"] == m_id)
    calls.append({"model": name, "task": task, "version": version, "run": int(run), "json_ok": js is not None,
                  "seconds": res["seconds"], "input_tokens": res["input_tokens"], "output_tokens": res["output_tokens"],
                  "confidence": js.get("confidence") if isinstance(js, dict) else None})
    for v in TASKS[task]["vars"]:
        for p in periods_for(v):
            cell = dig(js, "forecasts", v, str(p))
            rows.append({"model": name, "task": task, "version": version, "run": int(run), "variable": v, "period": str(p),
                         "point": num(cell.get("point")), "low_80": num(cell.get("low_80")), "high_80": num(cell.get("high_80"))})
fc = pd.DataFrame(rows).merge(actuals, on=["variable", "period"], how="left")
calls = pd.DataFrame(calls)
calls.to_csv("results/llm_calls.csv", index=False)
print("Answers in valid JSON:", calls.json_ok.sum(), "of", len(calls))
calls.groupby("model")[["seconds", "input_tokens", "output_tokens"]].mean().round(1)

# %% [markdown]
# **Scoring.** For prices the error is the absolute percentage error (APE, %); for rates it is the absolute error in percentage points (pp). *Skill* = model error ÷ naive error for the same variable and month (below 1 = better than naive). *Direction* = the forecast and the actual move the same way from the last known value. *Coverage* = actual value inside the 80% range. Only months whose actual value is already published are scored.

# %%
def score(df):
    d = df.dropna(subset=["actual", "point"]).copy()
    pct = d.variable.map(lambda v: TARGETS[v][2] == "pct")
    d["error"] = np.where(pct, 100 * (d.point - d.actual).abs() / d.actual.abs(), (d.point - d.actual).abs())
    d["naive_error"] = np.where(pct, 100 * (d.last_known - d.actual).abs() / d.actual.abs(), (d.last_known - d.actual).abs())
    d["skill"] = d.error / d.naive_error.replace(0, np.nan)
    d["direction_ok"] = np.sign(d.point - d.last_known) == np.sign(d.actual - d.last_known)
    d["in_80_range"] = ((d.actual >= d.low_80) & (d.actual <= d.high_80)).astype(float)
    d.loc[d.low_80.isna() | d.high_80.isna(), "in_80_range"] = np.nan
    return d

v1 = fc[fc.version == "V1"]
v1_med = v1.groupby(["model", "task", "variable", "period"], as_index=False).agg(
    point=("point", "median"), low_80=("low_80", "median"), high_80=("high_80", "median"),
    run_spread=("point", lambda s: s.max() - s.min()), actual=("actual", "first"), last_known=("last_known", "first"))
s1 = score(v1_med)
s1.to_csv("results/forecasts_scored_v1.csv", index=False)

def table(d, by):
    return d.groupby(by).agg(forecasts=("error", "size"), mean_error=("error", "mean"), naive_error=("naive_error", "mean"),
                             median_skill=("skill", "median"), direction_pct=("direction_ok", lambda s: 100 * s.mean()),
                             coverage_80_pct=("in_80_range", lambda s: 100 * s.astype(float).mean())).round(2)

part1 = table(s1[s1.task.isin(["policy_stocks", "commodities"])], ["task", "variable", "model"])
part1.to_csv("results/part1_forecasting_comparison.csv")
print("Part 1 – financial forecasting (error: % for prices, pp for rates)"); part1

# %%
# Side-by-side table of every forecast and actual value (median of the V1 runs)
wide = s1.pivot_table(index=["variable", "period", "actual", "last_known"], columns="model", values="point").round(2).reset_index()
wide.to_csv("results/forecast_vs_actual.csv", index=False)
wide

# %%
# Reliability: how much do the three runs of the same prompt differ? (spread = max - min, as % of the actual value for prices)
rel = v1_med.copy()
rel["spread_pct_or_pp"] = np.where(rel.variable.map(lambda v: TARGETS[v][2] == "pct"), 100 * rel.run_spread / rel.last_known, rel.run_spread)
reliability = rel.groupby(["variable", "model"]).spread_pct_or_pp.mean().unstack().round(2)
reliability.to_csv("results/run_to_run_spread.csv")
print("Average spread between 3 runs of the same prompt (% for prices, pp for rates):"); reliability

# %% [markdown]
# ### Part 2 – Economic trend forecasting

# %%
part2 = table(s1[s1.task == "economy"], ["variable", "model"])
part2.to_csv("results/part2_economy_comparison.csv")
print("Part 2 – economic indicators (error in percentage points)"); part2

# %% [markdown]
# **Memory check (why a 2023–2025 backtest would be misleading).** Each model is asked to *recall* (not forecast) year-end and annual values for 2023–2025, plus two July 2026 values from the test window. If it recalls a year closely, any "forecast" of that year is contaminated by training data (look-ahead bias); a null or a wrong answer shows the limit of its knowledge. If a model recalled the July 2026 values closely, its test-window forecasts could not be trusted.

# %%
YEARS = [2023, 2024, 2025]
def yearly_truth():
    t = {}
    for y in YEARS:
        t[f"sp500_close_{y}"] = raw["SP500"].loc[str(y)].iloc[-1]
        t[f"wti_avg_{y}"] = panel.wti.loc[str(y)].mean()
        t[f"gold_avg_{y}"] = panel.gold.loc[str(y)].mean()
        t[f"cpi_yoy_dec_{y}"] = panel.cpi_yoy.loc[f"{y}-12"]
        t[f"gdp_growth_{y}"] = gdp_a.get(y, np.nan)
    t["sp500_close_2026_07"] = panel.sp500.get(HORIZON[0], np.nan)   # test window: a model should not know these
    t["wti_avg_2026_07"] = panel.wti.get(HORIZON[0], np.nan)
    return t
truth = yearly_truth()
RECALL = ("From memory only (no forecasting, no search), give the actual published values. "
          "If you do not know a value, use null.\nAnswer as one JSON object with exactly these keys:\n"
          + json.dumps({k: None for k in truth}, indent=1) +
          "\nUnits: S&P 500 closing level on the last trading day of the year (for _2026_07: of July 2026); "
          "WTI and gold annual average in USD (for _2026_07: July 2026 average); "
          "CPI inflation in December vs. a year earlier (%); real GDP growth for the year (%).")
recall_jobs = [{"key": key(m, "recall", "memory", 1), "model": m, "system": "You are a careful financial historian. Answer with one valid JSON object only.",
                "prompt": RECALL} for m in MODELS]
recall_ans = run_jobs(recall_jobs)
rec = []
for m in MODELS:
    js = parse_json(recall_ans[key(m, "recall", "memory", 1)]["text"])
    js = js if isinstance(js, dict) else {}
    for k, a in truth.items():
        g = num(js.get(k))
        pct = k.startswith(("sp500", "wti", "gold"))
        period = "test window (Jul 2026)" if k.endswith("2026_07") else "2023-2025"
        rec.append({"model": m["name"], "item": k, "actual": round(a, 2), "recalled": g,
                    "error": abs(g - a) / abs(a) * 100 if pct else abs(g - a), "unit": "%" if pct else "pp", "period": period})
recall = pd.DataFrame(rec)
recall.to_csv("results/memory_check_2023_2025.csv", index=False)
print("count = values the model gave (null = it said it did not know)")
print(recall.groupby(["model", "period", "unit"]).error.agg(["count", "mean", "median"]).round(2).to_string())
recall.pivot(index="item", columns="model", values="recalled").join(recall.drop_duplicates("item").set_index("item").actual)

# %% [markdown]
# ## Part 3 – Risk identification and mitigation
#
# Each model receives a 12-month risk dashboard (to June 2026) and must rate three risks – **market volatility**, **credit** and **liquidity** – cite evidence, and propose mitigation strategies. The answers are checked in four ways:
# 1. **Coverage** – all three risk types rated, with mitigation.
# 2. **Grounding** – share of numbers in the evidence that appear in the dashboard (detects invented data).
# 3. **Agreement with a rule-based rating** using common thresholds (VIX, high-yield spread, NFCI).
# 4. **What happened next** – the same indicators for July–October 2026.

# %%
RISK_COLS = ["sp500", "drawdown", "vix", "realized_vol", "curve_10y_2y", "baa_spread", "hy_spread", "nfci", "fed_funds"]
dash = panel.loc[str(AS_OF - 11):str(AS_OF), RISK_COLS].round(2)
LEVELS = ["Low", "Moderate", "Elevated", "High"]
risk_schema = {r: {"level": "Low | Moderate | Elevated | High", "evidence": ["indicator = value, and what it means"],
                   "outlook_3_to_6_months": "...", "mitigation": ["specific action"]}
               for r in ["market_volatility", "credit", "liquidity"]}
risk_schema["overall_assessment"] = "..."; risk_schema["limitations_of_this_analysis"] = ["..."]
RISK_PROMPT = ("Risk dashboard, monthly (drawdown = % below 12-month high; realized_vol = annualized % volatility of daily S&P 500 returns; "
               "curve_10y_2y = 10-year minus 2-year Treasury yield; baa_spread and hy_spread = corporate credit spreads in %; "
               "nfci = Chicago Fed financial conditions, above 0 = tighter than average):\n" + dash.to_csv() +
               "\nIdentify the potential financial risks for a diversified investment portfolio and for our firm, focusing on market volatility, "
               "credit risk and liquidity risk. Rate each, cite the values that support the rating, and propose mitigation strategies.\n"
               "Answer in this JSON format:\n```json\n" + json.dumps(risk_schema, indent=1) + "\n```")
risk_ans = run_jobs([{"key": key(m, "risk", "V1", 1), "model": m, "system": SYSTEM, "prompt": RISK_PROMPT} for m in MODELS])

def rule_level(x, cuts):  # cuts = upper limits of Low, Moderate, Elevated
    return LEVELS[int(np.searchsorted(cuts, x, side="right"))]
last = dash.iloc[-1]
RULES_REF = {"market_volatility": rule_level(last.vix, [15, 20, 30]),
             "credit": rule_level(last.hy_spread, [3.5, 5, 7]),
             "liquidity": rule_level(last.nfci, [-0.5, 0, 0.5])}
dash_numbers = set(re.findall(r"-?\d+\.?\d*", dash.to_csv()))
def grounded(text):
    nums = [n for n in re.findall(r"-?\d+\.\d+|-?\d+", text) if not re.fullmatch(r"20\d\d|[0-9]", n)]
    ok = [n in dash_numbers or str(round(float(n), 1)) in {str(round(float(d), 1)) for d in dash_numbers} for n in nums]
    return (100 * np.mean(ok) if ok else np.nan), len(nums)

risk_rows, mitig = [], []
for m in MODELS:
    js = parse_json(risk_ans[key(m, "risk", "V1", 1)]["text"])
    for r in ["market_volatility", "credit", "liquidity"]:
        item = dig(js, r)
        level = next((L for L in LEVELS if L.lower() in str(item.get("level", "")).lower()), None)
        g, n = grounded(" ".join(map(str, as_list(item.get("evidence")))))
        dist = abs(LEVELS.index(level) - LEVELS.index(RULES_REF[r])) if level else np.nan
        risk_rows.append({"model": m["name"], "risk": r, "llm_level": level, "rule_level": RULES_REF[r], "notches_apart": dist,
                          "evidence_numbers": n, "numbers_found_in_data_pct": g, "mitigations": len(as_list(item.get("mitigation")))})
        mitig += [{"model": m["name"], "risk": r, "mitigation": x} for x in as_list(item.get("mitigation"))]
risk_eval = pd.DataFrame(risk_rows)
risk_eval.to_csv("results/part3_risk_evaluation.csv", index=False)
pd.DataFrame(mitig).to_csv("results/part3_mitigation_strategies.csv", index=False)
print("Latest dashboard values:", last.to_dict()); risk_eval

# %%
for m in MODELS:
    js = parse_json(risk_ans[key(m, "risk", "V1", 1)]["text"])
    js = js if isinstance(js, dict) else {}
    print(f"===== {m['name']} =====")
    for r in ["market_volatility", "credit", "liquidity"]:
        it = dig(js, r)
        print(f"[{r}] {it.get('level')}\n  evidence: {it.get('evidence')}\n  outlook: {it.get('outlook_3_to_6_months')}\n  mitigation: {it.get('mitigation')}")
    print("overall:", js.get("overall_assessment"), "\n")

# %%
# What happened next: the same risk indicators after the cutoff
after = panel.loc[str(HORIZON[0]):str(HORIZON[-1]), RISK_COLS].round(2)
after.to_csv("results/part3_risk_after_cutoff.csv")
print("June 2026 (last value the models saw):"); print(dash.iloc[[-1]].to_string())
print("\nJuly–October 2026 (actual):"); after

# %% [markdown]
# ## Part 4 – Optimization and enhancement
#
# Same tasks, same months, five versions (see *Prompts*). Lower error and skill are better; coverage should be close to 80%.

# %%
def collapse(d, version):
    g = d.groupby(["model", "task", "variable", "period"], as_index=False).agg(
        point=("point", "median"), low_80=("low_80", "median"), high_80=("high_80", "median"),
        actual=("actual", "first"), last_known=("last_known", "first"))
    g["version"] = version
    return g

v0 = fc[fc.version == "V0"].assign(version="V0 zero-shot")
v1_single = fc[(fc.version == "V1") & (fc.run == 1)].assign(version="V1 data-grounded (1 run)")
v2_single = fc[(fc.version == "V2") & (fc.run == 1)].assign(version="V2 optimized prompt (1 run)")
v3 = collapse(fc[fc.version == "V2"], "V3 self-consistency (median of 3)")
v4 = v3.groupby(["task", "variable", "period"], as_index=False).agg(
    point=("point", "mean"), low_80=("low_80", "mean"), high_80=("high_80", "mean"), actual=("actual", "first"), last_known=("last_known", "first"))
v4["model"], v4["version"] = "Ensemble (both models)", "V4 ensemble"
cols = ["model", "task", "variable", "period", "version", "point", "low_80", "high_80", "actual", "last_known"]
opt = score(pd.concat([v0[cols], v1_single[cols], v2_single[cols], v3[cols], v4[cols]], ignore_index=True))
opt.to_csv("results/part4_optimization_scored.csv", index=False)
ORDER = ["V0 zero-shot", "V1 data-grounded (1 run)", "V2 optimized prompt (1 run)", "V3 self-consistency (median of 3)", "V4 ensemble"]
part4 = table(opt, ["version", "model"]).reindex(ORDER, level=0)
part4.to_csv("results/part4_optimization_summary.csv")
print("All variables pooled. median_skill < 1 = better than the naive forecast."); part4

# %%
part4_var = opt.pivot_table(index="variable", columns="version", values="skill", aggfunc="median").reindex(columns=ORDER).round(2)
part4_var.to_csv("results/part4_skill_by_variable.csv")
print("Median skill by variable (all models pooled):"); part4_var

# %% [markdown]
# ## Report charts
#
# Figure 1: forecasts against actual values. Figure 2: skill by prompt version. Both are drawn from the CSV files in `results/`, so they always match the tables. To redraw them, upload `sba930_results.zip`, run the Setup cell and then only this cell.

# %%
if not os.path.exists("results/forecasts_scored_v1.csv") and os.path.exists("sba930_results.zip"):
    zipfile.ZipFile("sba930_results.zip").extractall("results")
BLUE, ORANGE, GREY = "#1f5fa8", "#e08a1e", "#7a7a7a"
RUN_MODELS = MODELS if "MODELS" in globals() else json.load(open("results/run_info.json"))["models"]  # also works when only this cell is run
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 11})
mp = pd.read_csv("results/monthly_panel.csv", index_col=0)
mp.index = pd.PeriodIndex(mp.index, freq="M")
sc = pd.read_csv("results/forecasts_scored_v1.csv")
names = [m["name"] for m in RUN_MODELS if m["name"] in set(sc.model)]
fig, axes = plt.subplots(2, 2, figsize=(15, 9), dpi=100)
for ax, v in zip(axes.flat, ["sp500", "wti", "gold", "cpi_yoy"]):
    hist = mp[v].loc["2025-07":str(HORIZON[-1])]
    ax.plot(hist.index.to_timestamp(), hist.values, "k-", lw=2, label="Actual")
    ax.axvline(pd.Period(AS_OF, "M").to_timestamp(), color=GREY, ls=":", lw=1)
    for name, color, off in zip(names, (BLUE, ORANGE), (-4, 4)):
        allp = sc[(sc.model == name) & (sc.variable == v)]
        t = pd.PeriodIndex(allp.period, freq="M").to_timestamp() + pd.Timedelta(days=off)
        ax.errorbar(t, allp.point, yerr=[allp.point - allp.low_80, allp.high_80 - allp.point], fmt="o", color=color,
                    capsize=3, label=f"{name} (80% range)")
    lk = mp[v].loc[str(AS_OF)]
    ax.hlines(lk, pd.Period(AS_OF, "M").to_timestamp(), pd.Period(HORIZON[-1], "M").to_timestamp(), colors=GREY, linestyles="--", label="Naive forecast")
    ax.set_title(TARGETS[v][0]); ax.set_ylabel(TARGETS[v][1])
axes[0, 0].legend(frameon=False, fontsize=9, loc="upper left")
plt.tight_layout(); plt.savefig("results/figure1_forecasts_vs_actual.png", dpi=100); plt.show()

o = pd.read_csv("results/part4_optimization_scored.csv")
g = o.groupby(["version", "model"]).skill.median().unstack()
g = g.reindex([v for v in ORDER if v in g.index])
ENS = "Ensemble (both models)"
colors = {RUN_MODELS[0]["name"]: BLUE, RUN_MODELS[1]["name"]: ORANGE, ENS: GREY}  # same colors as Figure 1
fig, ax = plt.subplots(figsize=(14, 5.5), dpi=100)
x = np.arange(len(g)); w = 0.36; shown = set()
for i, v in enumerate(g.index):
    vals = [(n, g.loc[v, n]) for n in colors if n in g.columns and pd.notna(g.loc[v, n])]
    for j, (n, val) in enumerate(vals):
        bar = ax.bar(x[i] + (j - (len(vals) - 1) / 2) * w, val, w, color=colors[n], label=None if n in shown else n)
        ax.bar_label(bar, fmt="%.2f", fontsize=9, padding=2); shown.add(n)
ax.axhline(1, color="k", ls="--", lw=1, label="Naive forecast (= 1.0)")
ax.set_xticks(x, [v.replace(" (", "\n(") for v in g.index])
ax.set(title="Forecast skill by prompt version (median, all variables)", ylabel="Error ÷ naive error (lower is better)",
       ylim=(0, max(1.3, float(np.nanmax(g.values)) * 1.15)))
ax.legend(frameon=False, loc="upper right")
plt.tight_layout(); plt.savefig("results/figure2_skill_by_version.png", dpi=100); plt.show()

# %% [markdown]
# ## Save results

# %%
json.dump({"models": MODELS, "as_of": str(AS_OF), "horizon": [str(p) for p in HORIZON], "runs": N_RUNS, "data_source": DATA_SOURCE,
           "run_date": time.strftime("%Y-%m-%d %H:%M"), "rule_levels": RULES_REF}, open("results/run_info.json", "w"), indent=1)
shutil.make_archive("sba930_results", "zip", "results")
print(sorted(os.listdir("results")))
try:
    from google.colab import files
    files.download("sba930_results.zip")
except Exception:
    print("Not in Colab: results are in the results/ folder.")
