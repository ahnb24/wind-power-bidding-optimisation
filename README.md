# Probabilistic wind power forecasting and risk-aware electricity market bidding

How much does a wind forecast help a generator decide how much electricity to sell a day ahead? This project follows a hypothetical 100 MW wind portfolio in Great Britain from weather forecast to cash settlement. It combines archived operational weather forecasts, probabilistic wind and price models, a Pyomo bidding model, and a historical replay using observed generation and prices.

In the April 2024 backtest, the reference risk-aware strategy earned **£145,560 more than risk-neutral bidding** and **£63,048 more than bidding the physical wind forecast**. Its advantage over the physical bid has substantial uncertainty. The paired 95% interval for the mean daily difference runs from **−£589 to +£5,242**. [Final research report (PDF)](output/pdf/Wind_Power_Forecasting_and_Bidding_Final_Report.pdf) · [Machine-readable backtest results](docs/results/april-backtest.json)

## April backtest

| Hourly commitment strategy | Simulated April revenue | Difference from physical bid | Mean daily revenue in the worst 5% of days |
|---|---:|---:|---:|
| Physical wind forecast | £1,412,647 | £0 | £6,881 |
| March-selected XGBoost wind forecast | £1,418,332 | +£5,685 | £10,387 |
| Bid the 75th percentile of wind generation | £1,441,177 | +£28,530 | £9,454 |
| Risk-neutral optimisation | £1,330,135 | −£82,512 | £510 |
| Mean-CVaR optimisation, risk weight 1 | £1,475,695 | +£63,048 | £11,208 |

![Cumulative April revenue relative to the physical wind forecast for three bidding strategies](docs/figures/incremental_revenue.png)

Every curve uses the same 720 hourly products. The risk-neutral strategy fell behind the physical benchmark after an early lead. The reference CVaR strategy beat the risk-neutral bid on 20 of the 30 days, with a paired 95% interval of £2,207 to £7,821 for its mean daily advantage. Its absolute imbalance totalled 32,406 MWh compared with 5,151 MWh for the physical bid. The simulation assumes full clearing and zero fees. The empirical worst-5% statistic uses just 1.5 days of probability mass.

## Forecasts and bidding decisions

**Inputs and timing.** The February–April 2024 dataset contains 90 auction days and 4,318 half-hour settlement intervals. GFS wind fields at 10 m and 100 m drive the physical and machine-learning models. Elexon supplies transmission-metered wind outturns and imbalance prices. NESO supplies hourly N2EX prices. February supplies initial training history, March supplies walk-forward validation and calibration, and April is the trading holdout. The pipeline checks forecast availability at the assumed 09:30 UK bidding decision. It joins delivery timestamps in UTC and applies Europe/London settlement-day boundaries. [Sources and coverage](docs/DATA_SOURCES.md)

**Point forecasts.** The site-weighted physical curve uses 698 wind sites. Among the April variants, weather-only XGBoost achieved a system-level mean absolute error of 934 MW versus 1,460 MW for the physical curve. The trading experiment used the XGBoost weather-and-history variant selected on eligible March labels. Its April error was 959 MW.

![Raw and recalibrated quantile reliability curves and forecast probability histograms for wind and both prices](docs/figures/calibration.png)

**Reading the calibration figure.** A reliable quantile forecast follows the diagonal. For example, roughly 10% of observations should fall below a forecast 10th percentile. Recalibration increased the observed coverage of nominal 90% intervals from 55.8% to 77.2% for day-ahead prices and from 65.0% to 84.7% for imbalance prices. Both still under-covered. Wind coverage rose to 97.4%, indicating intervals that were too wide on this sample.

**Settlement and optimisation.** For half-hour generation `W` and hourly commitment `B` in MW, revenue in pounds is `0.5 × [day_ahead_price × B + imbalance_price × (W − B)]`, with prices in GBP/MWh. Each day has 64 joint scenarios. HiGHS chooses one shared bid per hour between 0 and 100 MW. With zero exposure charges, a risk-neutral bid goes to a position bound according to the expected price spread. The mean-CVaR model also values the average revenue in the worst 5% of scenarios. [Market assumptions](docs/MARKET_ASSUMPTIONS.md)

![Trade-off between expected daily revenue and worst-five-percent scenario revenue at different risk weights](docs/figures/risk_frontier.png)

Moving from risk weight 0 to 1 reduced mean forecast-scenario revenue from £67,268 to £64,356 per day and raised mean revenue in the worst 5% of scenarios from £18,469 to £38,803 per day. This figure uses the forecast scenarios available to the optimiser. The April backtest above measures the bids against observed outcomes.

## Repository guide

| Location | Contents |
|---|---|
| [Source](src/wind_bidding/) and [configuration](configs/) | Data acquisition, forecast training, scenario generation, optimisation and replay |
| [Tests](tests/) | Calendar, as-of timing, scenario, solver and cashflow checks |
| [Batch scripts](scripts/) | Historical PBS jobs for bounded acquisition and compute |
| [Research log](docs/RESEARCH_LOG.md) and [known issues](docs/KNOWN_ISSUES.md) | Empirical results, coverage gaps, assumptions and limitations |

The completed experiment covers April 2024. The final report proposes 2022–2023 for training, 2024 for development, and 2025 for a future full-year test.

## Run the checks

From the repository root, use Python 3.12 and `uv`. GRIB decoding for weather acquisition also requires the native ecCodes library. The figures, report, and April summary above are included in the repository. Running the full experiment requires downloading the provider data.

```sh
uv run --locked --extra ml --extra plots pytest -q
uv run --locked --extra ml --extra plots ruff check .
```

## Run the Phase 0 pilot

Use Python 3.12 and `uv`. The initial lock is verified on Glasgow Central's x86-64 Linux compute nodes. It pins packages with wheels compatible with Central's glibc 2.17.

```sh
uv sync --locked
uv run --locked python -m wind_bidding.phase0
uv run --locked pytest -q
uv run --locked ruff check .
```

The original Glasgow Central phase used the following PBS submission from the project root.

```sh
mkdir -p .phase0
qsub -o "$PWD/.phase0/phase0-job.log" scripts/phase0.pbs
```

The default sample covers 5–11 February 2024. `data/phase0/` contains cached source responses, the four-message GRIB2 subset, the regional NetCDF, the aligned settlement table and `manifest.json` with hashes and measured sizes. Pass `--config` and `--output` to run a separate pilot. Start with a clean output directory when changing a sample.

See the [research log](docs/RESEARCH_LOG.md), [sources](docs/DATA_SOURCES.md), [market assumptions](docs/MARKET_ASSUMPTIONS.md) and [implementation plan](docs/IMPLEMENTATION_PLAN.md).

## Build the Phase 1 dataset

The configured pilot covers 1 February–30 April 2024. The market stage audits and freezes one shared price and generation snapshot. Weather workers process distinct delivery days and skip completed days after checking the product hashes. Assemble only after all daily builds succeed.

```sh
uv sync --locked
uv run --locked python -m wind_bidding.phase1_dataset market
uv run --locked python -m wind_bidding.phase1_dataset build
uv run --locked python -m wind_bidding.phase1_dataset assemble
```

On a compatible PBS system, submit `scripts/phase1-window.pbs` with `PHASE1_STAGE=market`, `build` or `assemble`. For build jobs specify `PHASE1_SHARDS` and a distinct zero-based `PHASE1_SHARD`. Submit the stages in order. For example, after the market job has succeeded:

```sh
mkdir -p .phase1/full
for shard in 0 1 2 3 4 5; do
  qsub -v "PHASE1_STAGE=build,PHASE1_SHARD=$shard,PHASE1_SHARDS=6" \
    -o "$PWD/.phase1/full/weather-$shard.log" scripts/phase1-window.pbs
done
```

The outputs are two combined Parquet tables, daily NetCDF cubes and source manifests under `data/phase1/pilot-2024-02-01_2024-04-30/`. The batch workers keep GRIB subsets in temporary storage while checking and cropping them. Each daily manifest retains the archive URL, timestamp and hash of each downloaded subset and index. The feature table contains forecast times, lead and decision horizon, and area-weighted wind-speed means and standard deviations at 10 m and 100 m. Wind and price outcomes are in a separate table on the same UTC intervals.

### Check one delivery day

```sh
uv sync --locked
uv run --locked python -m wind_bidding.market_audit 2024-02-01 2024-05-01
uv run --locked python -m wind_bidding.phase1
```

The audit uses an exclusive end date and checks FUELHH against the London settlement calendar in seven-day request batches. It logs bad records without filling gaps. The pilot uses the historical N2EX schedule and an assumed 09:30 UK decision. It chooses one complete GFS cycle available by that decision and writes `weather.nc`, `features.parquet`, `outcomes.parquet` and a verification manifest under `data/phase1/2024-02-05/`.

The original Central single-day job used `mkdir -p .phase1` and `qsub -o "$PWD/.phase1/pilot.log" scripts/phase1.pbs` from the project root. Pass `--day` to the Python command to change the delivery date.

## Evaluate the Phase 2 baselines

After Phase 1 assembly, copy the complete dataset to the location used by the downstream configs. From a fresh checkout, the following commands prepare the pilot and fetch the public wind forecasts and asset references.

```sh
uv run --locked python -c "from pathlib import Path; from shutil import copytree; copytree(Path('data/phase1/pilot-2024-02-01_2024-04-30'), Path('.phase2/pilot'))"
uv run --locked python -m wind_bidding.phase2 acquire --dataset .phase2/pilot --references .phase2/source
uv run --locked python -m wind_bidding.phase2 evaluate --dataset .phase2/pilot --references .phase2/source --output results/phase2
```

The full run reads the Phase 1 tables and daily NetCDFs, checks their hashes and writes `results/phase2/predictions.parquet` and `results/phase2/metrics.json`. March is the validation split and April is the pilot evaluation split. Each fit uses only target records already available at the first decision for that split.

If the reference cache is absent, run `acquire` with the same `--dataset` and `--references` paths before evaluation. Each official score includes its matched coverage and a persistence comparator on the same intervals. The historical PBS scripts describe the Glasgow Central workflow. Its scheduler was retired when Phase 2 was completed, so the final run used the local data copy.

## Train and evaluate the Phase 3 models

```sh
uv sync --locked --extra ml
uv run --locked --extra ml python -m wind_bidding.phase3
```

The default configuration uses the verified Phase 1 pilot and the saved Phase 2 predictions. The experiment tunes direct and physical-residual LightGBM and XGBoost models on four expanding March folds. April is evaluated after a single refit, with a fixed set of feature ablations for each library. The native models, feature ordering, settings, scores, and predictions are saved under `results/phase3/`. The `ml` extra uses CPU wheels and was verified on Windows x86-64.

## Build the Phase 4 probabilistic forecasts and scenarios

```sh
uv sync --locked --extra ml --extra plots
uv run --locked --extra ml --extra plots python -m wind_bidding.phase4
```

The run fits nine LightGBM quantiles for each of three targets. It estimates recalibration and residual dependence from March walk-forward forecasts with labels available before the first April bid. The April evaluation compares raw and recalibrated marginals, and compares independent, temporal-only and joint paths on the same calibrated samples.

`results/phase4/` contains the quantile models, `quantiles.parquet`, `scenarios.parquet`, `metrics.json`, and `calibration.png`. The scenario key is auction day, scenario ID, and UTC delivery start. Each `probability` is the weight of a whole scenario path, repeated across its delivery rows. Wind is in system-level MW and the price columns are in GBP/MWh. Each day-ahead hourly price is repeated across the two corresponding settlement intervals.

## Optimise the Phase 5 auction bids

```sh
uv run --locked --extra plots python -m wind_bidding.phase5
```

The run verifies the Phase 4 scenario archive and applies the portfolio capacity and sensitivity settings in `configs/phase5.toml`. It computes a mean wind forecast bid, solves a deterministic LP on the mean wind and price path, and solves stochastic risk-neutral and mean-CVaR LPs. HiGHS chooses one hourly commitment shared by all paths. Every strategy is evaluated on the full 64-path set at a common 95% confidence level, and the reduced-path trials use reproducible nested draws.

`results/phase5/` contains `bids.parquet`, `daily_scores.parquet`, `metrics.json`, and `risk_frontier.png`. Join the bid and diagnostics tables by `auction_day`, `experiment`, and `replicate`. The daily table records the objective, solver status, runtime, model size, feasibility and estimated loss CVaR. The run uses forecast paths exclusively. Phase 6 joins frozen commitments with observed generation and prices to calculate realised revenue.

## Replay the Phase 6 trading backtest

```sh
uv run --locked --extra plots python -m wind_bidding.phase6
```

The run replays the 30 April 2024 auctions defined in `configs/phase6.toml`. Run with `--stage freeze` to write the forecast-only bid ledger, or `--stage settle` to replay a saved ledger. The freeze validates delivery and availability times, reproduces ML selection using March labels available before April's first bid, and verifies the Phase 2–5 inputs against their manifests. The replay verifies the frozen ledger before reading the observed market outcomes. Use `--output` to specify a separate results directory.

`results/phase6/` contains the frozen bids, weather timing, interval settlements, paired daily results, and a cumulative revenue chart. `freeze_manifest.json` and `metrics.json` identify the input and output hashes. All strategies are compared with the physical forecast bid on their matched products. Elexon WINDFOR is a peak forecast reference and the NESO benchmark has partial coverage. The perfect-foresight row is an unattainable upper bound derived after settlement data become available.
