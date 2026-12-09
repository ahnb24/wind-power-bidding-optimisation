# Research log

## 6 December 2026 · Phase 0

Glasgow Central job `587155.headnode03.cent.gla.ac.uk` ran under PBS/Torque on `bbnode03` using Python 3.12.14. The scheduler reported exit status 0 and 23 seconds elapsed. The cached verification run `587156.headnode03.cent.gla.ac.uk` also exited 0. Six tests and Ruff passed, including a regression test for the early FUELHH timestamp conflict.

| Check | Observed result |
|---|---|
| Selective GRIB2 access | Four wind messages, 3,844,780 bytes from a 538,644,300-byte source object. |
| NetCDF round trip | `u` and `v` in m/s at two heights, 53 latitudes and 69 longitudes. Source metadata, coordinates and values matched after reopening. The compressed file was 69,429 bytes. |
| Forecast timing | 4 February 2024 at 00:00 UTC reference, 24-hour lead, valid at 00:00 UTC on 5 February. S3 last modified at 03:36:17 UTC and the pilot availability proxy was 06:00 UTC on 4 February, before the 09:30 UTC decision. |
| Market coverage | 336 FUELHH generation observations in MW, 336 DISEBSP half-hour prices and 168 N2EX hourly products. All joined periods had equal Elexon system buy and sell prices. |
| HiGHS 1.7.2 | In the synthetic two-scenario example, the risk-neutral bid was 100 MW with expected revenue £2,440 and worst-scenario revenue £1,000. The CVaR-weighted bid was 60 MW with both expected and worst-scenario revenue of £2,200. Both solves were optimal. |

Extrapolating one measured forecast file across 24 hourly leads and one daily cycle gives approximately 31.37 GiB/year for four selectively retrieved GRIB fields and 0.57 GiB/year after cropping and compressing into NetCDF. Keeping both for four years would use roughly 127.82 GiB before indexes, market data, caches and derived datasets. Actual sizes vary with forecast hour and selected fields.

See [data sources](DATA_SOURCES.md) for the missing and mistimed early FUELHH data found during boundary checks. Resolve the target-data issue and verify full-window coverage before choosing train, validation and final test dates.

## 6 December 2026 · Phase 1 first increment

Glasgow Central audit job `587157.headnode03.cent.gla.ac.uk` exited 0. The FUELHH audit recorded 4,318 valid half-hours out of 4,318 expected from 1 February to 30 April 2024, inclusive. On 2 January 2022 it accepted 46 of 48 expected intervals and recorded the missing period 44 and the incorrect timestamp for period 48. The audit preserves the raw responses and leaves these two intervals unavailable for modelling.

The 31 March and 27 October 2024 spot checks matched all 46 and 50 Elexon FUELHH and DISEBSP periods by settlement key and UTC start. The NESO archive covered the 23- and 25-hour N2EX delivery horizons on those dates. The 09:30 UK decision occurred at 09:30 UTC before the spring change and at 08:30 UTC before the autumn change, since the decision takes place the previous day.

Pilot job `587158.headnode03.cent.gla.ac.uk` exited 0 in 67 seconds. Fourteen tests and Ruff passed. The pilot covered 24 N2EX hourly products and 48 half-hours for the 5 February 2024 auction day. For all leads 23–46, it selected the 4 February 00:00 UTC GFS run with a 06:00 UTC availability proxy ahead of the 09:30 UTC decision. It reopened the daily NetCDF and both Parquet tables to verify their contents.

The 24 four-field GRIB2 subsets totalled 92,059,689 bytes. The compressed regional NetCDF was 1,025,019 bytes. At those observed sizes, a 90-day run would use about 7.7 GiB of selective GRIB plus 88 MiB of regional NetCDF, before caches and derived files. Verify compatible N2EX and imbalance coverage over the candidate window before scheduling that acquisition.

## 6 December 2026 · Phase 1 full pilot validated

Price audit job `587160` verified 4,366 FUELHH and DISEBSP half-hours and 2,183 N2EX hours over the complete UK settlement dates used to source the pilot. The EFA delivery window then selected exactly 4,318 settlement periods and 2,159 hourly products for 90 auction days from 1 February to 30 April 2024. Every selected Elexon system buy price equalled the system sell price.

Weather jobs `587162`–`587167` produced and verified all 90 daily NetCDFs. All days used the newest eligible GFS cycle under the six-hour lag and archive-timestamp policy. Selective downloads totalled 8,314,215,337 bytes and the compressed daily NetCDF files totalled 93,404,043 bytes. The raw subsets were staged temporarily and each daily manifest retained source hashes. The finished pilot occupied about 100 MiB on shared storage.

The first assembly identified a microsecond versus nanosecond storage dtype mismatch for the decision time. The final assembly standardised UTC feature timestamps to nanoseconds and verified the same daily checkpoints. Final job `587170` exited 0. All 15 tests and Ruff passed, as did the Phase 0 regression job `587168`. The combined Parquet tables have 4,318 feature rows and 4,318 matching outcome rows with no missing intervals, duplicates, or forecast availability proxies past the decision cutoff.

## 9 December 2026 · Phase 2 tabular benchmark

Glasgow Central SSH timed out before authentication. The local run used the hash-verified Phase 1 Parquet tables and acquired 16 reference files. The published forecasts were matched to the latest eligible issue using buffers of 5 minutes for Elexon and 15 minutes for NESO. The local locked suite passed 20 tests and Ruff, including a site-weighted daily NetCDF fixture and a hand-verified two-period settlement with a negative imbalance price. The native Windows ecCodes loader emitted a warning during backend discovery. NetCDF read and write tests still passed.

| Baseline | March MAE (MW) | April MAE (MW) |
|---|---:|---:|
| Persistence | 4,440 | 3,369 |
| Seasonal persistence | 5,665 | 4,582 |
| Climatology | 3,583 | 3,319 |
| History and calendar ridge | 3,593 | 3,141 |
| Weather ridge | 2,051 | 1,879 |
| Elexon WINDFOR peak reference | 1,480 | 1,559 |
| NESO day-ahead incentive | 1,228 (1,484 rows) | 1,410 (60 rows) |

March had 1,486 scoring periods and 1,364 eligible training outcomes. April had 1,440 scoring periods and 2,850 eligible training outcomes. On the April comparison, the weather ridge reduced MAE by 1,490 MW relative to persistence, with a paired 95% block-bootstrap interval of 759–2,164 MW lower. The NESO April result covers 4.2% of periods. The source reports no verified publication time for those issued values, and the conservative timing rule leaves most April rows unavailable. Two late-published zero targets in March are retained and flagged.

The locked repeat run reproduced `predictions.parquet` byte for byte. A separate 33,168-byte NCAR GDEX NetCDF subset for the 4 February 2024 00:00 UTC GFS run at lead 24 exercised the complete interpolation and power-curve path. All 698 historical sites fell inside the crop and the capacity-weighted power fraction was 0.8116. This is a single forecast lead used for a smoke test. The empirical site-weighted comparison remains pending access to the original daily Phase 1 weather cubes. [NCAR GDEX archive and THREDDS access](https://gdex.ucar.edu/datasets/d084001/dataaccess/).

## 9 December 2026 · Phase 2 full benchmark validated

SSH access to Glasgow Central returned, and `qsub` reported that the scheduler had retired. The 90 original daily NetCDF files and their manifests were transferred in a 91 MiB archive and verified by SHA-256. The locked Windows evaluation checked each input cube against the original Phase 1 manifest. All 698 sites fell inside the weather grid. All 20 tests and Ruff passed.

| Physical-curve result | March validation | April evaluation |
|---|---:|---:|
| Scored half-hours | 1,486 | 1,440 |
| MAE (MW) | 1,546 | 1,460 |
| RMSE (MW) | 1,918 | 1,761 |
| Bias (MW) | −505 | −371 |
| Training-fitted effective scale (MW) | 17,638 | 17,489 |

The physical curve had the lowest April MAE among the fully covered models. Its MAE was 98 MW below the Elexon peak reference on the same 1,440 half-hours. The paired three-day block-bootstrap interval for the physical-minus-Elexon difference was −385 to +179 MW, so the comparison is inconclusive. In March the physical curve was 66 MW higher on the full matched sample. These are pilot comparisons for the FUELHH transmission-metered target.

The full export has 2,926 prediction rows. The statistical and official forecast columns exactly matched the previous tabular run. The calibrated site-weighted forecast is present on every row. Results and provenance are in `results/phase2/`.

## 9 December 2026 · Phase 3 deterministic forecasting

LightGBM 4.6.0 and XGBoost CPU 3.1.3 ran locally from the dependency lock. Model selection used four expanding March folds and 1,458 outcome labels available by the first April decision at 08:30 UTC on 31 March. The last 28 March labels were excluded from selection and are included in the retrospective March score. Each April tree fit used 2,658 rows with all feature groups available. The physical calibration used 2,850 cutoff-eligible rows. All four direct and hybrid searches selected depth 2, 140 rounds, learning rate 0.05 and a minimum leaf threshold of 40. [LightGBM parameters](https://lightgbm.readthedocs.io/en/v4.6.0/Parameters.html) · [XGBoost parameters](https://xgboost.readthedocs.io/en/release_3.1.0/parameter.html).

| Forecast | March walk-forward MAE (MW) | April MAE (MW) |
|---|---:|---:|
| LightGBM weather-only | 1,257 | 935 |
| XGBoost weather-only | 1,255 | 934 |
| LightGBM full direct | 1,304 | 1,010 |
| XGBoost full direct | 1,292 | 1,000 |
| LightGBM full hybrid | 1,261 | 1,045 |
| XGBoost full hybrid | 1,271 | 1,042 |
| Site-weighted physical curve | 1,570 | 1,460 |
| Elexon WINDFOR peak reference | 1,480 | 1,559 |

Weather-only variants include calendar and decision-horizon covariates and the unscaled site power fraction. April scores in the table cover the same 1,440 periods. The March physical benchmark recalibrated at every fold cutoff, giving it a different protocol from the single-fit March result reported for Phase 2.

On the April pilot, the XGBoost weather-only ablation lowered MAE by 526 MW versus the physical curve. The paired 95% circular block-bootstrap interval for the difference was −818 to −329 MW. Removing weather from the full direct models increased April MAE by 2,995 MW for LightGBM and 3,119 MW for XGBoost. Adding generation history or lagged imbalance prices increased the point error relative to the corresponding smaller feature set, and the paired intervals included zero. Both residual models improved on the standalone physical curve. Their differences from the same-family full direct models were inconclusive. The XGBoost hybrid MAE was 775 MW in the lower forecast-wind subset compared with 835 MW for the direct model. In the upper forecast-wind subset it was 1,528 MW compared with 875 MW for the direct model. Those subsets contained 398 and 122 April periods respectively. Their forecast-wind thresholds came from the training distribution.

The output has 2,926 distinct half-hour forecast rows. All ten native models reproduced their stored predictions after reload, and repeating the experiment reproduced prediction and model hashes. All 23 tests and Ruff passed. `results/phase3/` contains the models, predictions and scores, including RMSE, bias, horizon groups and paired comparisons.

## 9 December 2026 · Phase 4 probabilistic forecasts and joint scenarios

Fitted nine LightGBM quantiles for wind at half-hour resolution, day-ahead prices at hourly resolution and imbalance prices at half-hour resolution. Calibrated with March walk-forward forecasts and a freeze at the first April auction decision, 31 March at 08:30 UTC. The eligible calibration sample contained 1,458 wind rows, 705 day-ahead products, and 1,361 imbalance rows. Support checks used the 20,413 MW pre-pilot NESO capacity proxy and preserved signed prices. [LightGBM quantile objective](https://lightgbm.readthedocs.io/en/v4.6.0/Parameters.html).

| Target | Raw April CRPS approximation | Recalibrated CRPS approximation | Raw 90% coverage | Recalibrated 90% coverage |
|---|---:|---:|---:|---:|
| Wind (MW) | 637.28 | 658.90 | 94.4% | 97.4% |
| Day-ahead price (GBP/MWh) | 13.63 | 12.92 | 55.8% | 77.2% |
| Imbalance price (GBP/MWh) | 24.24 | 24.06 | 65.0% | 84.7% |

CRPS integrates pinball loss across the quantile grid with endpoint-capped tails and trapezoid quadrature. April marginal verification covered 1,440 wind rows, 720 distinct hourly prices and 1,440 imbalance rows. Price intervals widened and coverage improved after recalibration, with persistent lower-tail underpricing. Wind intervals became too wide for the nominal coverage and the wind CRPS worsened. The predeclared joint experiment used the recalibrated marginals for all targets. The calibration figure and metrics record the raw and recalibrated results.

The scenario archive used 27 eligible complete March residual days. It exported 64 paths for each of 30 April auctions, or 92,160 path-by-period rows. Marginal samples matched exactly across the independent, temporal-only and joint methods. Joint variogram score was 0.1667 versus 0.2494 independently and 0.1670 with temporal dependence alone. The paired joint-minus-independent difference was −0.0827 with a 95% interval of −0.0923 to −0.0731. Energy scores were 1.3609, 1.3487 and 1.3502 respectively. The improvement was concentrated in temporal structure. Joint day-ahead/imbalance residual correlation was 0.33 compared with 0.64 observed, and wind–price residual correlations had the wrong sign on the April sample. The cross-variable variogram comparison was inconclusive.

All 28 tests and Ruff passed. Reloading the 27 native models reproduced the quantiles, and repeating the run reproduced the model, quantile and scenario hashes. The quantile file has 65,835 rows across March and April. The scenario file passed the as-of template, probability, hourly price alignment and support checks. Artifacts are in `results/phase4/`.

## 9 December 2026 · Phase 5 auction bidding

Ran 18 configurations per day across 30 April auctions on the local Windows workspace. The solver used the locked Pyomo 6.8.2 and HiGHS 1.7.2. All 510 LPs terminated optimally. The exports contain 12,960 hourly bid rows and 540 daily score rows, including the mean wind forecast benchmark. The settlement audit independently evaluated 320 paths on 7 April and reconciled expected and tail revenue and absolute imbalance, with maximum monetary error below £0.000001. Synthetic checks cover 23-, 24-, and 25-hour auction days and surplus and shortfall under negative prices. [Pyomo HiGHS interface](https://pyomo.readthedocs.io/en/6.8.2/api/pyomo.contrib.appsi.solvers.highs.Highs.html).

| Strategy | Mean expected revenue (£/day) | Mean revenue in the worst 5% of daily scenarios (£/day) | Expected absolute imbalance (MWh/day) |
|---|---:|---:|---:|
| Bid mean wind | 61,164 | 20,118 | 164 |
| Deterministic and risk-neutral LPs | 67,268 | 18,469 | 1,246 |
| CVaR weight 0.25 | 65,676 | 35,479 | 1,144 |
| CVaR weight 1 | 64,356 | 38,803 | 1,095 |
| CVaR weight 5 | 63,570 | 39,261 | 1,069 |

The deterministic and risk-neutral LPs selected identical bids at the position bounds on all 720 products. Under single-price settlement with zero exposure cost, both objectives rank the same mean price spreads. Risk weight 1 reduced mean expected revenue by 4.3% and increased mean revenue in the worst 5% of daily scenarios by £20,335 relative to risk neutrality. It still placed 85% of hourly bids at the position bounds. These scores use the Phase 4 forecast scenarios and average the daily tails.

At risk weight 1, optimising with 90%, 95%, and 97.5% confidence yielded mean worst-5% revenue of £37,129, £38,803, and £38,450 respectively when scored at a common 95%. The 16-, 32-, and 64-path fits scored £23,997, £32,446, and £38,803 on those same full evaluation sets. The first two results average three nested random draws per day, and the full scenario sets include the fitted paths. The £1 and £5 per MWh hypothetical exposure costs lowered expected absolute imbalance to 1,029 and 786 MWh/day. At £5 per MWh the expected market revenue was £63,811/day and expected net revenue was £59,882/day.

Rounding the reference CVaR commitments to the historical 0.1 MW lot gave a feasible lower bound within £1.21/day on average and £4.52 on the worst day of the continuous upper bound for the weighted objective. These differences also bound the improvement obtainable over those rounded bids by optimising on the lot grid. [Historical GB auction specification](https://www.nordpoolgroup.com/4a3355/globalassets/download-center/rules-and-regulations/product-specifications-gb-valid-from-10-july-23.pdf).

The repeat run reproduced the hourly bid and frontier image hashes. Daily scores and solver diagnostics matched exactly aside from measured runtimes. All 37 tests and Ruff passed. Phase 6 will test realised outcomes using the frozen bid decisions.

## 9 December 2026 · Phase 6 historical trading backtest

Replayed 30 April 2024 EFA auctions for the 100 MW hypothetical portfolio. The forecast-only stage checked the archived weather, fit and release timestamps and the Phase 2–5 manifests before writing 10,830 commitments. It selected the XGBoost weather-and-history forecast on the 1,458 March validation labels available by 31 March at 08:30 UTC. The selected model's validation MAE was 1,257 system MW. The independent replay read the outcomes after checking the saved commitment hashes.

The replay produced 23,100 half-hour strategy settlements over 720 hourly products. The market sample included 53 negative day-ahead products and 224 negative imbalance intervals. The replay converted half-hour MW to MWh and applied the verified single imbalance price. Each attainable commitment was applied to exactly two half-hours, and paired revenue differences reconciled to the signed market spread and difference in commitments. All complete strategies were bounded above by the unattainable perfect-foresight strategy. [Elexon imbalance pricing](https://www.elexon.co.uk/bsc/settlement/imbalance-pricing/).

| Strategy | Realised April revenue (£) | Difference vs physical (£) | Mean worst 5% of daily revenue (£/day) |
|---|---:|---:|---:|
| Persistence | 1,408,722 | −3,925 | 13,645 |
| Physical forecast | 1,412,647 | 0 | 6,881 |
| XGBoost wind forecast | 1,418,332 | +5,685 | 10,387 |
| Wind quantile 0.75 | 1,441,177 | +28,530 | 9,454 |
| Deterministic and risk-neutral LPs | 1,330,135 | −82,512 | 510 |
| Mean–CVaR with risk weight 1 | 1,475,695 | +63,048 | 11,208 |
| Perfect foresight, unattainable | 2,271,711 | +859,063 | 38,926 |

The reference CVaR bid earned £145,560 more than risk neutrality and led on 20 of 30 days. Its mean daily difference was £4,852 with a paired 95% interval of £2,207 to £7,821. Against the physical bid the reference CVaR difference was £2,102/day with a paired interval of −£589 to £5,242. The total absolute imbalance rose from 5,151 MWh for the physical bid to 32,406 MWh for the reference CVaR bid. The 0.75 wind quantile sensitivity earned £951/day more than the physical bid, with an individual paired interval of £446 to £1,456/day. Quantile and risk-weight comparisons are exploratory and the individual intervals are unadjusted for multiple comparisons. [Circular block resampling](https://statistics.stanford.edu/technical-reports/circular-block-resampling-procedure-stationary-data).

The archived WINDFOR peak forecast covered all 720 products and earned £11,219 more than the matched physical bids. The official NESO half-hour forecast qualified for 30 products and earned £494 more on precisely those hours. The simulation uses zero fees and assumed full clearing. April provides the available forecast-based holdout. Its empirical 95% revenue tail averages the lowest 1.5 days of probability mass.

An independent repeat built the same ledger with the market outcome file absent. Adding the verified outcomes for settlement reproduced all output hashes. All 44 tests and Ruff passed. Artifacts are in `results/phase6/`.
