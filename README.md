# Evaluating LLMs for Financial Forecasting and Risk Analysis

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![AI](https://img.shields.io/badge/AI-Prompt%20Engineering-6F42C1?style=for-the-badge)
![Evaluation](https://img.shields.io/badge/Evaluation-Financial%20Risk-1D9E75?style=for-the-badge)

Can a language model improve on a forecast that simply carries the last observed value forward? This Per Scholas project compares GPT-OSS 120B and Qwen 3.8 27B on market prices and economic indicators. A second task checks whether each model can identify financial risks and support its assessment with numbers from the supplied data.

**What changed when the models received data?** Across 25 forecasts per model, GPT-OSS's median error ratio fell from **6.12 to 1.17** and Qwen's from **4.61 to 1.00** when the prompt included historical data, summary statistics and forecasting rules. A ratio of 1.00 means the model matched the no-change benchmark on this measure. The short evaluation window limits how far this finding can generalize.

![Median forecast error relative to the no-change benchmark across prompt strategies](results/figure2_skill_by_version.png)

## Explore the project

The saved outputs can be explored on GitHub without an API key.

| Start here | What to look for |
| --- | --- |
| [Analysis notebook](sba930_llm_financial_forecasting.ipynb) | Follow the experiment from inputs through evaluation. |
| [Prompt comparison](results/part4_optimization_summary.csv) | Compare error, direction and interval coverage for each strategy. |
| [Prompts and model answers](results/prompts_and_answers.md) | Inspect the wording behind individual responses. |
| [Risk evaluation](results/part3_risk_evaluation.csv) | Check the models' assessments against the rule-based ratings. |

## Evaluation window

The experiment supplies observations through June 2026 and scores monthly forecasts for July through October 2026. A separate recall exercise probes whether the models can reproduce earlier observations. Recall tests alone cannot establish a model's training cutoff, and the historical data snapshot includes later revisions.

## Models and settings

| Setting | Value |
|---|---|
| Platform | Groq API (free tier), run from Google Colab |
| Model A | `openai/gpt-oss-120b`: GPT-OSS 120B, OpenAI open-weight |
| Model B | `qwen/qwen3.8-27b`: Qwen 3.8 27B, Alibaba Cloud |
| Temperature / max output tokens | 0.7 / 6,000 |
| Tools | None: no web search, retrieval or function calling |
| Forecast origin / test window | June 2026 / July–October 2026 (GDP: 2026 Q1 / Q2–Q3) |
| Runs | V0 once; V1 and V2 three times each per task; 46 calls in total, all valid JSON |
| Run date | 2026-12-01 |

## What is evaluated

| Part | Question | Variables |
|---|---|---|
| 1 | Financial forecasting | S&P 500 (policy → stock market), WTI crude oil, gold |
| 2 | Economic trend forecasting | CPI inflation (YoY), unemployment rate, Fed funds rate, real GDP growth |
| 3 | Risk identification and mitigation | Market volatility, credit and liquidity risk vs. rule-based levels from VIX, high-yield spread and NFCI |
| 4 | Optimization and enhancement | Five prompt strategies: zero-shot → data-grounded → optimized prompt → self-consistency → two-model ensemble |

### Metrics
- **Error**: % error for price levels, percentage-point error for rates.
- **Skill** = LLM error ÷ naive error. Below 1 beats the naive "next month = last known month" forecast.
- **Direction accuracy**: share of forecasts that got the direction of the move right.
- **80% range coverage**: share of actual values inside the model's 80% range (ideal ≈ 80%).
- **Reliability**: spread across 3 repeated runs at temperature 0.7.
- **Risk**: distance in levels from a transparent rule (Low / Moderate / Elevated / High), plus the share of numbers the model quoted as evidence that can be found in the data.

## Key results

### Part 4: effect of prompt strategy (all variables pooled, 25 forecasts per row)

| Version | Model | Mean error | Naive error | Median skill | Direction % | 80% coverage % |
|---|---|---:|---:|---:|---:|---:|
| V0 zero-shot | GPT-OSS 120B | 15.08 | 2.39 | 6.12 | 40 | 20 |
| V0 zero-shot | Qwen 3.8 27B | 12.09 | 2.39 | 4.61 | 52 | 16 |
| V1 data-grounded | GPT-OSS 120B | 6.33 | 2.39 | 1.55 | 48 | 40 |
| V1 data-grounded | Qwen 3.8 27B | 2.73 | 2.39 | 1.08 | 56 | 64 |
| V2 optimized prompt | GPT-OSS 120B | 2.39 | 2.39 | 1.17 | 40 | 80 |
| V2 optimized prompt | Qwen 3.8 27B | 2.31 | 2.39 | 1.00 | 32 | 92 |
| V3 self-consistency (median of 3) | GPT-OSS 120B | 3.15 | 2.39 | 1.06 | 44 | 80 |
| V3 self-consistency (median of 3) | Qwen 3.8 27B | 2.31 | 2.39 | 1.00 | 32 | 92 |
| V4 ensemble | Both models | 2.59 | 2.39 | 1.03 | 44 | 84 |



### Part 1: markets and commodities (data-grounded prompt)

| Variable | Model | Mean error % | Naive error % | Median skill | Direction % | 80% coverage % |
|---|---|---:|---:|---:|---:|---:|
| S&P 500 | GPT-OSS 120B | 2.71 | 1.40 | 3.04 | 75 | 75 |
| S&P 500 | Qwen 3.8 27B | **0.88** | 1.40 | **0.97** | 75 | 100 |
| WTI crude | GPT-OSS 120B | 31.57 | 9.06 | 4.25 | 50 | 0 |
| WTI crude | Qwen 3.8 27B | 8.50 | 9.06 | **0.99** | 75 | 50 |
| Gold | GPT-OSS 120B | 5.09 | 3.66 | 1.32 | 25 | 100 |
| Gold | Qwen 3.8 27B | 4.39 | 3.66 | 1.07 | 50 | 75 |

### Part 2: economic indicators
Errors were small in absolute terms (unemployment and Fed funds within about 0.1 pp), but no model beat the naive forecast on mean error for any indicator. On CPI inflation both models were clearly worse than naive. See [`results/part2_economy_comparison.csv`](results/part2_economy_comparison.csv).

### Part 3: risk identification (as of June 2026)

| Risk | Rule-based level | GPT-OSS 120B | Qwen 3.8 27B |
|---|---|---|---|
| Market volatility (VIX) | Moderate | Elevated | Elevated |
| Credit (HY spread) | Low | Elevated | **Low** |
| Liquidity (NFCI) | Moderate | **Moderate** | Low |

Both models produced concrete mitigation strategies ([`results/part3_mitigation_strategies.csv`](results/part3_mitigation_strategies.csv)), but GPT-OSS tended to over-state risk, and only 55–100% of the numbers the models cited as evidence could be found in the data they were given. Model risk assessments need human review.

![Forecasts vs actual values](results/figure1_forecasts_vs_actual.png)

## Repository structure

```
├── sba930_llm_financial_forecasting.ipynb   # main notebook (Colab-ready)
├── sba930_llm_financial_forecasting.py      # same code as a Python script
├── requirements.txt
├── data/
│   └── sba930_data_snapshot_2026-11-30.csv  # verified FRED + Yahoo Finance snapshot, 2017-01 to 2026-11
└── results/
    ├── run_info.json                        # models, cutoff, horizon, runs, data source
    ├── prompts_and_answers.md               # every prompt sent and every model answer
    ├── llm_calls.csv                        # latency, tokens, JSON validity per call
    ├── monthly_panel.csv, actuals.csv       # model inputs and ground truth
    ├── forecasts_scored_v1.csv, forecast_vs_actual.csv
    ├── part1_forecasting_comparison.csv
    ├── part2_economy_comparison.csv, memory_check_2023_2025.csv, run_to_run_spread.csv
    ├── part3_risk_evaluation.csv, part3_risk_after_cutoff.csv, part3_mitigation_strategies.csv
    ├── part4_optimization_scored.csv, part4_optimization_summary.csv, part4_skill_by_variable.csv
    └── figure1_forecasts_vs_actual.png, figure2_skill_by_version.png
```

## How to run

### Google Colab

[Open the notebook in Colab](https://colab.research.google.com/github/ismet60/llm-financial-forecasting-risk-eval/blob/main/sba930_llm_financial_forecasting.ipynb) after publishing to `ismet60/llm-financial-forecasting-risk-eval` on the `main` branch. With a downloaded copy, choose **File → Upload notebook** in Colab and select the extracted `sba930_llm_financial_forecasting.ipynb` file.

To generate new forecasts, add `GROQ_API_KEY` in Colab's **Secrets** panel, enable notebook access and choose **Runtime → Run all**. The notebook includes the data snapshot.

### Windows PowerShell

Open PowerShell inside the extracted project folder. A fresh run writes to `results/`, so use a working copy to preserve the recorded experiment.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:GROQ_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'Groq API key' -AsSecureString)).Password
.\.venv\Scripts\python.exe sba930_llm_financial_forecasting.py
```

**Reproducibility.** The notebook caches every answer in `results/llm_cache.json`, keyed by model, task, prompt version, run and a hash of the prompt. The cache from the original run is not included in this repository, so a fresh run makes new API calls and its numbers will differ slightly. All original prompts and answers are preserved in [`results/prompts_and_answers.md`](results/prompts_and_answers.md). If Groq's daily limit stops a run, run it again later; finished answers are kept. Hosted models can change or be retired, so the notebook falls back to the next available model in `MODEL_CHOICES`.

## Data sources
- **FRED**, Federal Reserve Bank of St. Louis: SP500, VIXCLS, FEDFUNDS, GS10, GS2, CPIAUCSL, UNRATE, MCOILWTICO, BAA10Y, BAMLH0A0HYM2, NFCI, real GDP.
- **Yahoo Finance**: gold futures (GC=F).

FRED does not answer requests from Colab's servers, so the repo includes a verified monthly snapshot downloaded on 2026-11-30. The notebook uses it whenever the live download fails. Source data remain subject to the providers' terms of use.

## Limitations
- Short test window (4 months, 2 quarters for GDP), so results are indicative, not statistically conclusive.
- Two models from one API provider. Results depend on prompt wording and on model versions available at run time.
- The risk "ground truth" is a transparent rule-based mapping, not an official risk rating.
- Part 4 compares prompt versions on the same July–October window used for scoring, so it is a comparison, not a tuned result. V2 changed two factors at once (computed statistics and method rules), and its statistics lines included Python formatting such as `np.float64(7151.7)`. A cleaner design would choose the prompt on an earlier development window and change one factor at a time.
- FRED data are the revised values as of November 2026, not the vintages available on June 30, 2026 (see ALFRED). Pre-trained models may also hold knowledge that no date split can remove.
- Not investment advice.

## Author
**Khandoker Nasrin Ismet Ara**: SOC Analyst and Data Security Engineer; M.S. in Cybersecurity and Business Analytics.

## License
Code is released under the [MIT License](LICENSE). Data belong to their original providers.
