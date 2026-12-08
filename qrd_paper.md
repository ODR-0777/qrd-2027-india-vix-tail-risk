# Does India VIX Improve One-Day-Ahead Tail-Risk Forecasts for the NIFTY Index?

## A leakage-safe walk-forward study of historical simulation, EWMA, GARCH, and an implied-volatility augmented HAR model

**Author:** Om Deepak Raut  
**Affiliation:** R.A Podar College Of Commerce And Economics, Department of Logistics, Materials & Supply Chain Management, Mumbai, India  
**Corresponding author:** Om Deepak Raut  

## Abstract

India VIX is an option-implied measure of expected NIFTY volatility over the next 30 calendar days. It is widely used as a market-stress indicator, but a high implied-volatility reading need not produce a well-calibrated one-day-ahead tail-risk forecast. This paper tests whether India VIX adds useful information beyond return-based volatility models for daily NIFTY 50 Value-at-Risk and Expected Shortfall forecasting.

We compare four models: 250-day historical simulation, EWMA, rolling GARCH(1,1), and a log-scale heterogeneous autoregressive model augmented with India VIX. The evaluation uses 3,323 out-of-sample trading days from 2017 to 2026. All forecasts are produced by a 750-observation rolling window. The design prevents future information from entering either model fitting or the forecast. We evaluate 5% one-day-ahead VaR using violation rates and Kupiec unconditional-coverage tests. We also report Expected Shortfall exceedance magnitudes, absolute-return RMSE, QLIKE loss, and results conditional on high and low India VIX regimes.

Historical simulation and GARCH deliver the best unconditional VaR calibration. Their violation rates are 4.94% and 4.97%, with Kupiec p-values of 0.864 and 0.927. The India VIX augmented model produces only 2.08% violations, so it is significantly conservative at the 5% threshold. Its average Expected Shortfall forecast, 2.54%, is close to the realized average loss among VaR exceedances, 2.67%. In high-VIX periods, it reduces the violation rate to 3.00%, compared with 6.85% for GARCH. The cost is weaker QLIKE volatility accuracy and excessive conservatism. The main result is therefore conditional, not universal: India VIX improves the magnitude and regime sensitivity of tail-risk forecasts, but it should not replace a calibrated return-based model without a second-stage threshold calibration.

**Keywords:** India VIX; NIFTY 50; Expected Shortfall; Value-at-Risk; volatility forecasting; GARCH; HAR; emerging markets

## 1. Introduction

Volatility forecasts are useful only when they translate into decisions that survive out-of-sample evaluation. In risk management, this requirement is stricter than obtaining a low average forecast error. A model can forecast the conditional scale reasonably well and still produce poor tail probabilities. Conversely, an intentionally conservative model can reduce the frequency of losses beyond the forecast threshold while overstating the capital requirement. These differences matter for market makers, asset managers, and financial institutions operating in an emerging market.

India VIX is a natural candidate input for this problem. The National Stock Exchange defines India VIX as an option-price-based measure derived from out-of-the-money NIFTY option quotes. It represents expected market volatility over the next 30 calendar days [1]. That forward-looking horizon differs from a one-day-ahead risk forecast. The index may contain information not present in past returns, but it may also embed a volatility risk premium, maturity mismatch, and a response to stress that is too slow or too large for a daily forecast.

This paper asks a narrow question: **Does India VIX improve one-day-ahead NIFTY 50 tail-risk forecasts beyond return-based benchmarks?** The question is deliberately operational. Improvement is not defined as one statistic. A useful model should combine acceptable 5% VaR coverage, accurate tail-loss magnitude, and reasonable volatility forecast loss.

The paper makes three contributions. First, it evaluates an India-specific implied-volatility signal in a leakage-safe rolling design that extends through December 2026. Second, it compares the proposed specification with historical simulation, EWMA, and GARCH rather than with a weak single benchmark. Third, it separates unconditional performance from performance in high- and low-VIX regimes. The regime analysis matters because a model that looks conservative on average may be valuable during stress.

The results reject a simple claim that India VIX improves every dimension of risk forecasting. Historical simulation and GARCH have the closest unconditional 5% violation rates. The India VIX augmented model has substantially fewer violations and therefore fails unconditional coverage at the nominal threshold. Yet its Expected Shortfall magnitude is closest to the realized magnitude of exceedances, and its forecast scale rises materially in high-VIX conditions. India VIX is therefore useful as a state variable for tail severity, but not as an uncalibrated replacement for a return-based VaR model.

## 2. Related literature and research gap

The classical volatility literature models persistence through conditional variance dynamics. GARCH remains a transparent benchmark because it captures volatility clustering with a small number of parameters. The HAR framework provides a different interpretation. It represents heterogeneous market horizons through daily, weekly, and monthly volatility components. Recent work has also studied time-series foundation models for realized volatility. Goel et al. evaluate TimesFM against econometric benchmarks and report that incremental fine-tuning can improve volatility forecasting [2]. That work motivates interest in adaptive models, but it does not answer whether a locally available implied-volatility index improves one-day tail-risk calibration in India.

A separate literature emphasizes that volatility forecasting and tail-risk forecasting are not interchangeable. Liao shows that models which explicitly account for jumps can improve VaR performance in emerging-market data [3]. The mechanism is intuitive. A model may have acceptable average volatility loss while missing the distributional behavior of large movements. India VIX is not a jump decomposition, but it may respond quickly to anticipated stress. Its value should therefore be assessed using tail metrics, not only QLIKE or squared-error measures.

The present study fills a smaller but practically relevant gap. It tests whether an option-implied signal that represents a 30-day expectation improves a one-day risk forecast for the NIFTY 50 under strict walk-forward evaluation. The paper treats calibration and conservatism as separate outcomes. This distinction prevents a model from being called “better” merely because it generates fewer breaches.

## 3. Data

The analysis uses daily NIFTY 50 closing prices and daily India VIX observations. The series were downloaded on 7 December 2026 through the Yahoo Finance chart interface using the `yfinance` Python package. The ticker identifiers were `^NSEI` and `^INDIAVIX`. The usable common sample runs from 13 April 2010 through 7 December 2026 and contains 4,074 complete observations. The first 750 observations form the initial estimation window. The out-of-sample evaluation therefore contains 3,323 one-day-ahead forecasts.

The return is the log close-to-close return,

$$r_t = \log(P_t)-\log(P_{t-1}).$$

The analysis uses the decimal form of the return in computation. India VIX is converted to its natural logarithm. The input is not treated as a realized volatility measure. It is an implied index with a 30-calendar-day target horizon. This distinction is central to the interpretation of the results.

The data source is convenient and reproducible, but it is not the primary exchange archive. A conference version should preserve the downloaded raw file and, if the submission portal permits, add a second run using the official NSE historical-data download. This is a data-provenance improvement, not a change to the statistical design.

## 4. Forecasting design

### 4.1 Forecast target and evaluation timing

At each evaluation date $t$, every model uses only observations dated $t$ or earlier. The forecast concerns the return on the next available trading day, $r_{t+1}$. The model is refit in a rolling window of 750 observations. The window contains roughly three years of trading days and limits the influence of remote market regimes.

The primary tail probability is $\alpha=0.05$. A VaR forecast $q_{t+1,\alpha}$ is a loss threshold expressed here as a return quantile. A violation occurs when $r_{t+1}<q_{t+1,\alpha}$. Expected Shortfall is the conditional mean return below the VaR threshold for parametric models. For historical simulation, it is the empirical mean of returns below the rolling 5% quantile.

### 4.2 Historical simulation

The historical-simulation forecast uses the empirical 5% quantile of the previous 750 returns. Its Expected Shortfall is the mean of the observations below that quantile. This benchmark makes no distributional assumption and provides a direct comparison for models that impose a conditional scale.

### 4.3 EWMA

The EWMA variance is

$$\sigma^2_{t+1|t}=(1-\lambda)\sum_{j=0}^{W-1}\lambda^j r_{t-j}^2 \Big/ (1-\lambda^W),$$

with $\lambda=0.94$, the conventional RiskMetrics decay factor. Under a zero-mean normal innovation assumption, VaR is $z_{0.05}\sigma_{t+1|t}$ and Expected Shortfall is $-\sigma_{t+1|t}\phi(z_{0.05})/0.05$ in return units.

### 4.4 GARCH benchmark

The GARCH benchmark estimates a zero-mean GARCH(1,1) model in each rolling window. The conditional variance follows

$$\sigma_t^2=\omega+\alpha r_{t-1}^2+\beta\sigma_{t-1}^2.$$

The model uses Gaussian innovations to keep the comparison transparent. A GARCH forecast is converted into a normal 5% VaR and normal Expected Shortfall. The model is refit every five evaluation observations to reduce repeated numerical optimization while preserving a strictly historical information set. The most recent fitted forecast is carried forward between refits.

### 4.5 India VIX augmented HAR-style model

The proposed model forecasts next-day log absolute returns. Let $a_t=\log(|r_t|)$ and let $RV_{k,t}$ be the mean squared return over the previous $k$ observations. The specification is

$$a_{t+1}=c+\beta_1a_t+\beta_2\log(RV_{5,t})+\beta_3\log(RV_{22,t})+\beta_4\log(RV_{66,t})+\beta_5\log(IndiaVIX_t)+\varepsilon_{t+1}.$$

The daily, weekly, and monthly terms are motivated by the heterogeneous-horizon structure of HAR models. Ridge regression with a small penalty of $10^{-3}$ estimates the coefficients within each rolling window. The forecast is transformed back to a daily standard deviation using a lognormal smearing correction. The correction is estimated from the in-window residual variance. VaR and Expected Shortfall then use the same zero-mean normal mapping as the EWMA and GARCH models.

This model is not presented as a new deep-learning architecture. Its purpose is diagnostic. It isolates the incremental value of a liquid option-implied market signal while retaining an interpretable volatility structure.

## 5. Evaluation criteria

The primary calibration statistic is the violation rate. A correctly calibrated 5% VaR has an expected violation rate of 5%. The Kupiec unconditional-coverage likelihood-ratio test evaluates the null that the observed rate equals 5% [4]. A small p-value rejects correct unconditional coverage. This test does not establish independence of violations, so the results should not be interpreted as a full conditional-coverage validation.

We report three supplementary measures. First, mean exceedance is the mean absolute loss among VaR violations. It describes tail severity conditional on a breach. Second, QLIKE is computed as

$$QLIKE_t=r_t^2/\hat\sigma_t^2+\log(\hat\sigma_t^2).$$

Lower values are preferred. Third, absolute-return RMSE compares $|r_t|$ with the model-implied expected absolute return under a normal distribution. We also split the evaluation sample at the median India VIX observed during the evaluation period. The split is descriptive and is not used to select model parameters.

## 6. Results

### 6.1 Full-sample performance

Table 1 reports the full-sample results. Historical simulation has a violation rate of 4.94%, almost exactly the 5% target. GARCH is similarly calibrated at 4.97%. Their Kupiec p-values are 0.864 and 0.927, respectively. EWMA produces 5.75% violations and is close to, but not within, the conventional 5% rejection boundary with a p-value of 0.053.

The India VIX augmented model produces 69 violations out of 3,323 observations, or 2.08%. The Kupiec statistic strongly rejects the 5% coverage null. This is not evidence that the model is unsafe in the usual direction. It means that its VaR threshold is too conservative for a nominal 5% target. Its average forecast daily scale is 1.23%, compared with 0.94% for GARCH and 0.92% for the historical and EWMA scale used in the comparison.

The conservative VaR is accompanied by a useful ES result. The realized mean absolute loss on violation days is 2.67%. The India VIX augmented model forecasts an average Expected Shortfall magnitude of 2.54%. Historical simulation forecasts 2.37%, GARCH 1.94%, and EWMA 1.90%. The implied-volatility model therefore comes closest to the observed severity of realized tail losses, although the comparison is conditional on different numbers of violations.

The QLIKE ranking points in the opposite direction. Historical simulation and EWMA have QLIKE values of -8.418, GARCH has -8.387, and the India VIX augmented model has -8.329. Lower is better. India VIX improves tail conservatism and tail magnitude estimation in this experiment, but it does not improve the point forecast of conditional volatility under QLIKE.

**Table 1. Full-sample one-day-ahead results, 2017 to 2026**

| Model | Observations | Violations | Violation rate | Kupiec p-value | Mean exceedance | Mean ES forecast | QLIKE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Historical simulation | 3,323 | 164 | 4.94% | 0.864 | 2.36% | 2.37% | -8.418 |
| EWMA | 3,323 | 191 | 5.75% | 0.053 | 2.05% | 1.90% | -8.418 |
| GARCH(1,1) | 3,323 | 165 | 4.97% | 0.927 | 2.22% | 1.94% | -8.387 |
| India VIX augmented HAR | 3,323 | 69 | 2.08% | <0.001 | 2.67% | 2.54% | -8.329 |

Percentages are absolute return magnitudes. The Kupiec test evaluates the 5% unconditional-coverage null. Lower QLIKE is better.

### 6.2 High- and low-VIX regimes

Table 2 shows why the full-sample result should not be reduced to a ranking. In the high-VIX half of the sample, the India VIX augmented model has a 3.00% violation rate. Historical simulation, EWMA, and GARCH have rates of 7.81%, 6.91%, and 6.85%. The augmented model therefore responds more aggressively to stress and produces fewer threshold breaches. Its mean Expected Shortfall forecast is 3.12%, compared with a realized mean exceedance of 3.03%. That calibration of tail magnitude is close.

In the low-VIX half, the augmented model generates only 1.15% violations. GARCH produces 3.07%, EWMA 4.58%, and historical simulation 2.05%. This shows that the augmented model remains conservative when the market is calm. It does not merely target stress periods. A practical implementation would need a calibration layer that maps the model’s risk score to a desired tail probability.

The regime split also reveals a limitation of a one-dimensional implied-volatility input. India VIX carries information about expected scale, but its 30-day option-implied horizon does not automatically identify the one-day return distribution. The model appears to use the signal as a stress amplifier. That behavior is valuable for capital protection, but it is not sufficient for nominal VaR calibration.

![India VIX and one-day-ahead volatility forecasts over the evaluation sample. The dashed line marks the median India VIX used for the descriptive regime split.](outputs/vix_and_forecasts.png)

**Figure 1.** India VIX and forecast daily volatility. The augmented model rises more strongly with the implied-volatility state than the EWMA benchmark.

**Table 2. Performance by India VIX regime**

| Regime | Model | Violations | Violation rate | Mean exceedance | Mean ES forecast | QLIKE |
|---|---|---:|---:|---:|---:|---:|
| High VIX | Historical simulation | 130 | 7.81% | 2.55% | 2.55% | -7.877 |
| High VIX | EWMA | 115 | 6.91% | 2.51% | 2.35% | -7.877 |
| High VIX | GARCH(1,1) | 114 | 6.85% | 2.55% | 2.30% | -7.836 |
| High VIX | India VIX augmented HAR | 50 | 3.00% | 3.03% | 3.12% | -7.855 |
| Low VIX | Historical simulation | 34 | 2.05% | 1.62% | 2.19% | -8.961 |
| Low VIX | EWMA | 76 | 4.58% | 1.34% | 1.45% | -8.961 |
| Low VIX | GARCH(1,1) | 51 | 3.07% | 1.49% | 1.59% | -8.941 |
| Low VIX | India VIX augmented HAR | 19 | 1.15% | 1.71% | 1.96% | -8.804 |

The median India VIX in the evaluation sample defines the two regimes. Lower QLIKE is better.

## 7. Discussion

The central finding is a calibration-severity trade-off. GARCH and historical simulation are stronger choices when the objective is a nominal 5% unconditional VaR. The India VIX augmented model is stronger when the objective is to recognize stress and estimate the size of losses beyond the threshold. Calling one model the overall winner would conceal the decision problem.

There are three possible explanations for the conservatism of the augmented model. First, India VIX is a 30-day expected-volatility index, while the forecast horizon is one trading day. Second, option-implied volatility can include compensation for volatility risk, so it need not equal the physical expected volatility under the return measure. Third, the log-absolute-return model predicts scale, while VaR calibration also depends on skewness, excess kurtosis, and time-varying dependence. The normal mapping used here intentionally leaves these distributional features unmodeled.

The result has a practical implication. An institution could use India VIX as an input to a risk escalation or capital buffer rule while retaining a calibrated return-based model for the formal VaR threshold. A second-stage calibration could map the augmented score to empirical conditional quantiles. That extension should be tested with conditional-coverage and Expected Shortfall backtests rather than assumed to work.

The paper also provides a caution for machine-learning comparisons. A model that lowers the number of tail breaches can look attractive without being calibrated. Reviewers and practitioners should inspect the nominal target, the number of breaches, the magnitude of breaches, and forecast loss jointly. The recent literature on foundation models makes a similar case for careful benchmark design. Higher model capacity does not remove the need for a correct evaluation protocol [2].

## 8. Limitations and next steps

This study has five limitations. First, the empirical data were obtained through Yahoo Finance rather than downloaded directly from the NSE archive. The raw file and retrieval timestamp are saved with the replication package, but a final version should cross-check the observations against NSE data. Second, the analysis uses daily closing prices. Intraday data would permit jump-robust realized measures and a more direct test of jump-sensitive risk forecasting.

Third, the India VIX augmented model uses a normal conditional innovation distribution. This is a deliberate benchmark choice, but it likely contributes to the gap between volatility accuracy and tail calibration. Student-t, skewed-t, and filtered historical-simulation variants are natural extensions. Fourth, the Kupiec test checks unconditional coverage only. Christoffersen independence and conditional-coverage tests should be added in a revision. Fifth, the model comparison does not yet include transaction-cost-aware portfolio allocation. The current conclusions concern risk forecasting, not trading profitability.

The next empirical stage should add official NSE data, Student-t GARCH, filtered historical simulation, conditional-coverage tests, and a Diebold-Mariano comparison for forecast loss. A useful extension would test whether India VIX contains incremental information after controlling for option-implied skew and the term structure of NIFTY volatility. These extensions are more likely to produce a durable contribution than adding an opaque model without addressing calibration.

## 9. Conclusion

India VIX contains useful information for one-day-ahead NIFTY 50 tail-risk forecasting, but its value is conditional on the evaluation objective. Historical simulation and GARCH provide the most reliable unconditional 5% VaR calibration in the study. The India VIX augmented HAR-style model is more responsive in high-volatility periods and gives an Expected Shortfall magnitude close to realized tail losses. It is nevertheless too conservative at the nominal 5% VaR level and has weaker QLIKE volatility accuracy.

The evidence supports a hybrid use of implied volatility. India VIX should be treated as a stress-sensitive state variable or a component of a calibrated risk system, not as a drop-in replacement for a return-based VaR model. The main contribution is therefore not a claim of universal model superiority. It is a reproducible demonstration that volatility forecast accuracy, VaR calibration, and tail-severity estimation can point to different models in the Indian market.

## Reproducibility statement

The analysis script, raw downloaded series, manifest, forecast panel, summary tables, and figure are included with this submission package. The main script is `analysis.py`. It creates a rolling 750-observation estimation window, fits all models without future observations, writes the forecast panel to `outputs/forecast_panel.csv`, writes the tables to `outputs/metrics.csv` and `outputs/regime_metrics.csv`, and saves the diagnostic plot to `outputs/vix_and_forecasts.png`. The environment used Python 3 with `yfinance`, `arch`, `scikit-learn`, `pandas`, `numpy`, `scipy`, `matplotlib`, and `statsmodels`.

## References

[1]: https://nsearchives.nseindia.com/web/sites/default/files/inline-files/India_VIX_comp_meth.pdf "India VIX computation methodology"

[2]: https://arxiv.org/html/2505.11163 "Foundation Time-Series AI Model for Realized Volatility Forecasting"

[3]: https://pmc.ncbi.nlm.nih.gov/articles/PMC7147854/ "The benefit of modeling jumps in realized volatility for risk prediction: Evidence from Chinese mainland stocks"

[4]: https://fraser.stlouisfed.org/files/docs/publications/bog_feds/feds_1995-024.pdf "Techniques for Verifying the Accuracy of Risk Measurement Models"

[5]: https://www.bis.org/publications/201901-standards-minimum-capital-requirements-market-risk.pdf "Minimum capital requirements for market risk"

[6]: https://finance.yahoo.com/quote/%5ENSEI/history/ "NIFTY 50 historical data"

[7]: https://finance.yahoo.com/quote/%5EINDIAVIX/history/ "India VIX historical data"
