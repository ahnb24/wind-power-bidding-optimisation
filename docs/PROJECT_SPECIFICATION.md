# Project specification

The research question is whether adaptive probabilistic wind forecasts improve the risk-adjusted economic performance of a hypothetical GB generator submitting price-taking day-ahead commitments. Compare realised incremental daily revenue and downside risk to a forecast-based bidding benchmark, with uncertainty estimated from paired days using a method that accounts for serial dependence.

Use archived operational weather, visible-at-decision market features and realised generation and prices. The minimum pipeline has independent stages for acquisition and provenance, GRIB-to-NetCDF processing, feature construction, forecasting, scenario generation, bidding, and settlement/evaluation. Keep delivery intervals, forecast reference times and availability times explicit. Validate the MW and MWh conversions at their boundaries.

Initial research design uses persistence, climatology, a physical power curve and an interpretable statistical model. Compare LightGBM and a hybrid baseline, calibrate probabilistic wind and price forecasts, and construct joint historical residual trajectories. A single scenario-invariant bid per day-ahead product feeds an LP with HiGHS. Establish the full pipeline on three months before a multi-year acquisition. Record the evidence for any exclusions before model selection.
