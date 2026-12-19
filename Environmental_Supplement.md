# Exploratory environmental covariates

For Buxar, Kahalgaon, LCT Ghat, Raj Mahal, Khagra and Diamond Harbour we used CPCB coordinates to retrieve ERA5 air temperature and precipitation through Open-Meteo (n.d.-b). We averaged daily mean temperature and summed daily precipitation over the preceding calendar month. We retrieved daily GloFAS discharge through the Open-Meteo Flood API (Open-Meteo, n.d.-a). We used the logarithm of one plus the preceding monthly mean discharge in cubic metres per second.

The nearest discharge cells returned median flows of about 3,854 and 4,026 m³/s at LCT Ghat and Raj Mahal, respectively. The remaining four medians were below 4 m³/s, inconsistent with the intended main-channel comparison. We restricted discharge analysis to the two plausible cells. These gridded estimates are proxies for flow. This exploratory comparison is not gauge validation.

Within each subset we refitted ridge models with training-only feature standardisation, first with the eight baseline predictors and then with one or more environmental inputs. The weather and discharge archives were accessed retrospectively. Their issue-time availability was not tested.

**Table S1. Matched ridge comparisons.** Errors are in mg/L. All rows use the same lag and calendar terms within each subset.

| sites | training | test | added | BOD | DO |
| --- | --- | --- | --- | --- | --- |
| six | 343 | 88 | base | 0.3092 | 0.4426 |
| six | 343 | 88 | rain | 0.3204 | 0.4482 |
| six | 343 | 88 | temp | 0.3229 | 0.439 |
| six | 343 | 88 | temp+rain | 0.3237 | 0.4479 |
| two | 90 | 30 | base | 0.0909 | 0.3724 |
| two | 90 | 30 | flow | 0.0885 | 0.3661 |
| two | 90 | 30 | rain | 0.0914 | 0.3741 |
| two | 90 | 30 | temp | 0.0898 | 0.3691 |
| two | 90 | 30 | temp+rain | 0.0901 | 0.3736 |
| two | 90 | 30 | temp+rain+flow | 0.0872 | 0.362 |

Adding temperature alone reduced DO MAE slightly in the six-site analysis. Adding both weather variables increased the error for each indicator. In the smaller flow subset, both indicators showed modest reductions when all three environmental inputs were included (Table S1). The two nearby stations contributed only 30 targets. The differences cannot support a network-wide claim about discharge.

Open-Meteo. (n.d.-a). Flood API [GloFAS river discharge]. https://open-meteo.com/en/docs/flood-api

Open-Meteo. (n.d.-b). Historical weather API [ERA5]. https://open-meteo.com/en/docs/historical-weather-api