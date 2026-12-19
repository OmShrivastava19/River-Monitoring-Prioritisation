# Online Resource 1

Prioritising river water quality monitoring for recurrent exceedances and new threshold crossings

Om Shrivastava and Bhupendra Panchal  
Environmental Monitoring and Assessment • Correspondence shrivastava.24bsa10362@vitbhopal.ac.in

## Reproduce the study

Extract to a writable folder. Use Python 3.12 with a clean environment. Keep a separate copy of the original outputs. Installation requires access to packages. The original spreadsheets are excluded. To rebuild, obtain the 14 files listed in sources.csv from the provider and save them as data/0.xlsx through data/13.xlsx. The download command below automates retrieval if those URLs remain available. Skip that command if the spreadsheets are already present. The pipeline checks every hash before processing. Cached raw API responses are omitted. The daily series and query URLs are included.

```
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python download.py
python run.py
python verify.py
```

On Windows activate with .venv/Scripts/activate.bat in Command Prompt. The run checks all 14 workbook hashes and rebuilds the tables, logs and figures in place. The optional command sha256sum -c reference.sha256 tests exact outputs on compatible systems. Minor numerical differences can occur across CPUs and libraries. verify.py checks the core scientific results. Model fitting is independent of the conference dashboard. The manuscript is supplied separately.

## Input records and provenance

- sources.csv links each numbered workbook in data/ to its source URL and SHA-256. The Ganga Knowledge Portal catalogue is at https://gyanganga.ai/grwqr_data.aspx . Periods follow worksheet headers. The 2025 roster defines the 112 codes. Historical coverage differs across codes.
- prep.py writes cells.csv with raw text, workbook, sheet, Excel row and column. Each slot is a within-month position, without an assumed day of sampling. sites.csv gives an example label for each code. UK, UP, BH, JH and WB refer to Uttarakhand, Uttar Pradesh, Bihar, Jharkhand and West Bengal.
- report_extract.csv records dated entries, page and printed dates from CPCB interstate reports 8 to 11. Source URLs are https://cpcb.gov.in/NGTMC/ganga_Interstate8.pdf , https://cpcb.gov.in/NGTMC/ganga_Interstate9.pdf , https://www.cpcb.gov.in/NGTMC/ganga_Interstate10.pdf and https://cpcb.gov.in/NGTMC/ganga_Interstate11.pdf . FC is retained for provenance only. checks.py compares six sites by month in overlap.csv. Lowercase fields are report means and capitals are workbook means. Of 165 comparisons, 153 agree for DO and 150 for BOD. Check checks.log for exceptions. rounds.csv separately checks the earlier 2025–26 extraction from the same portal. Agreement there tests transcription only.
- geo.csv and daily.csv contain the six coordinates and daily covariates. Cached Open-Meteo responses and request URLs are in data/. Credit Open-Meteo (https://open-meteo.com/), ECMWF/Copernicus ERA5 and GloFAS. Air temperature is in °C, precipitation in mm and modelled discharge in m³/s. analysis.py aggregates the previous calendar month and restricts the flow analysis to two sites. Discharge represents a grid estimate. download.py and met.py are optional network tools that can overwrite inputs. Use only on a separate copy.
- five_states.json uses public-domain Natural Earth 1:50m administrative geometry from https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_admin_1_states_provinces.geojson . Mapped rates describe eligible monitoring records within each state. They cannot establish safety at an unsampled site.

## Data dictionary and analysis order

1. model.py constructs samples.csv and months.csv. DO and BOD are dissolved oxygen and biochemical oxygen demand in mg/L. BDL entries use half the reported limit. nDO and nBOD count readings. minDO and maxBOD retain extremes. tm equals 12 times year plus month. windows.csv contains paired outcomes with three complete preceding months. Suffixes 1, 2, 3 and 12 denote monthly lags. JJAS covers June through September. Training ends December 2023, calibration covers 2024 and testing covers January 2025 through March 2026. Lagged measurements update each month.
2. predictions.csv gives obs and model forecasts by target. last, avg and annual use persistence, the three-month mean and prior year with persistence fallback. AR3 and season_ridge use target lags without and with annual harmonics. ridge, RF and boost use both indicators and harmonics. neural.py fits five target-specific LSTM initialisations. LOSO excludes a station from fitting while retaining its history at prediction. scores.csv gives pooled errors, R², a score relative to within-site variation, centred correlation and equally weighted site MAE. subsets.csv reports split results.
3. risk.csv stores estimated event probability. An event requires any DO below 5 or BOD above 3 mg/L in the target month. All test events were BOD exceedances. onset denotes a flagged month following a monthly maximum BOD of 3 mg/L or less. These flags support research screening only.
4. analysis.py writes intervals.csv and test_intervals.csv. Calibration uses the finite-sample 90% absolute residual quantile. The latter file includes explicit bounds for three models. priority.csv gives performance under monthly allocations rounded up, with fractional credit for tied ranks. peak is previous maximum BOD, static is the 2024 station flag frequency with pooled fallback, and uniform gives equal weight. alloc files retain 20% weights for the full panel, Uttar Pradesh and months with two BOD results. priority_block.csv gives recall differences and percentile limits from 10,000 circular three-month block resamples. hydro.csv and weather_windows.csv document covariate comparisons.
5. robustness.py writes history_only.csv, classifier_heldout.csv and diagnostics in robustness.log. The latter include probability bins, censoring checks and sensitivity to disputed records. figures.py generates Fig1 through Fig5 as PNG and EPS. The associated captions are in the manuscript.

## Additional analyses

Run extension.py after the base analyses, or run run.py for the entire workflow. The extension regenerates Figure 6 and the following files.

- inventory.csv lists reported station labels, first and last observed YYYYMM, measurement counts, available coordinates and eligibility. state_summary.csv describes the final panel. The DO and BOD ranges apply to monthly means in mg/L. annual_all.csv and annual_fixed.csv separate changing and continuous cohorts. The latter requires 60 complete windows during 2021–2025.
- policies.csv gives one row per target year and rule. Year 2025 includes January–March 2026. The training cutoff is December of year minus two. The immediately preceding year supplies site frequencies. Combined flags include low DO. The columns bod, new and repeats concern only BOD. Repeats counts selected repeats. Slots and hits allow fractional credit at tied cutoffs.
- decisions.csv contains final scores and selection weights (suffix W). boost estimates any flag, history uses prior-year flags, direct and logit target new crossings, frequency uses prior-year crossings, on and again are conditional crossing and repeat risks with zeros outside their groups. mix suffixes indicate percent weight on crossings. delay omits lag one. omit excludes LCT Ghat 2023 training targets. floorW reserves one slot per state and then ranks remaining stations. See extension.log for the geographic comparison.
- ranges.csv reports paired recall differences against historical flag frequency as proportions. Multiplication by 100 gives percentage points. lagcheck.csv compares seasonal ridge with persistence. Low and high denote percentile endpoints. conditional.csv evaluates scores against BOD status within prior-status strata. AP means average precision. Brier values are probability diagnostics only for scores estimating the relevant conditional outcome. Weighted priorities are ranking scores.
- yamuna.csv records BOD (mg/L) from Ministry of Jal Shakti, Lok Sabha Question 1949, Annexure I, page 3, checked 19 December 2026 at https://sansad.in/getFile/lsapps/loksabhaquestions/annex/185/AU1949_T18t1B.pdf?source=lsapps . The cover gives 31 July 2025. The annexure heading prints 2024 but its table explicitly labels the monitoring year as 2025. March at Palla is absent. No interpolation was used. The four series are transcribed in extension.py and used only for descriptive counts.
- Original retrieval dates for the archived workbooks were unavailable. Hashes identify the copies used. Computational checks do not establish field accuracy.


## Threshold robustness and Figure 7

Run sensitivity.py after extension.py. The full run.py command invokes both. The sensitivity file holds four refitted BOD cutoffs in mg/L. The training split, windows and monthly allowance are identical across cutoffs. History is the recalculated 2024 flag rate. Boost uses training through 2023. Updated uses training through 2024. ConditionalGB and conditionalLR train after a non-exceedance only. RestrictedHistory applies the same eligibility rule to the prior-year ranking. All restricted methods retain the original monthly allowance. Columns eligible, AP and Brier refer to the previously non-exceeding group. Diff, low and high compare crossing recall against unrestricted history, as fractions, using three-month blocks. Ties at the margin receive fractional credit. The prediction file has 1,524 rows per cutoff. tradeoff.csv supplies the coordinates for Figure 7. Environmental_Supplement.md contains Table S1.

## Provenance and rights

The study uses secondary data. Source providers retain their respective rights. Check redistribution terms for derived records and extracts before public release. The source workbook hashes identify the exact versions used. A change in a source file requires reconciliation before reuse.
