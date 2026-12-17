# Predicting Chicago O’Hare’s First Snowfall

**Data Bootcamp Final Project** · Akhil Vadivel Karthik, Veer Parkash, Julie Yang

| File | Contents |
| --- | --- |
| [`01_eda.ipynb`](01_eda.ipynb) | Exploratory data analysis |
| [`02_modeling.ipynb`](02_modeling.ipynb) | Modeling, test results and 2026-27 forecast |
| [`data.py`](data.py) | Data loading and season construction |

## Introduction

Chicagoans often wonder whether a warm or cold September hints at an early or late first snow. The question also has practical weight: city crews plan road salt and plow staffing ahead of winter, and O’Hare, one of the busiest airports in the country, has to be ready to de-ice planes and clear runways.

This project tests the idea by predicting the number of days after October 1 until the first measurable snowfall (at least 0.1 inch) at O’Hare, using only weather observed in September. We compared four models: a training-average baseline, ridge regression, a random forest and PatchTST, a transformer for time series trained from scratch.

PatchTST had the lowest mean absolute error (11.90 days), but it beat the baseline (12.00 days) by only a tenth of a day. We then used all four models to forecast the 2026-27 season, and they predicted a first snow between November 14 and 17, 2026. The first measurable snow instead arrived on December 14, during a very strong El Niño. Our main finding is that September weather carries almost no usable signal about the first snow.

## Data Description

The data are NOAA NCEI daily summaries for the O’Hare station (USW00094846), covering January 1, 1959 through June 30, 2026: 24,653 days of minimum and maximum temperature, precipitation and snowfall. There was 1 missing precipitation value and 186 missing snowfall values. Missing snowfall is counted as no snow, which can make a first snow look later than it was. The 1996 season (January 9) is later than the official record of December 28 and is likely affected.

We grouped the days into 67 seasons (1959 to 2025). For each season the target is the days from October 1 to the first snowfall of 0.1 inch or more. The average is 47.1 days (about November 17), with a standard deviation of 16.8 days and a range from 11 days (October 12) to 100 days (January 9).

From each September we built five summary features: mean low (55.2°F on average), mean high (75.4°F), late-September low (the average low of the last seven days), coldest low (40.8°F on average, never below 28°F) and total precipitation (3.3 inches on average, from 0.02 to 13.6 inches).

## Exploratory Data Analysis

![First snowfall by season and its distribution](first_snow_history.png)

First-snow dates swing widely from one season to the next. Most fall between about 38 and 55 days after October 1 (the middle half of seasons), with a few very late outliers. The 10-season average moves over time but shows no steady enough pattern for us to rely on.

![September features against days to first snow](september_vs_snow.png)

In the training seasons, every feature’s correlation with the target was close to zero: 0.03 for mean low, -0.01 for mean high, 0.02 for late-September low, 0.13 for coldest low and -0.06 for precipitation. A single feature therefore explains at most about 2 percent of the variation in first-snow dates. This was an early warning that prediction would be hard.

## Models and Methods

The module `data.py` loads the data and builds the seasons, one notebook covers exploration and a second covers modeling. The last 13 seasons (2013 to 2025) were held out as a test set and never used for fitting or tuning. We split by time rather than at random because a real forecast always predicts a future season from past ones.

- **Baseline** predicts the average training-season value for every test season. Any useful model has to beat it.
- **Ridge regression** standardizes the five features and chooses its penalty by cross-validation over 20 values from 0.01 to 1,000, which lets it shrink weak coefficients toward zero.
- **Random forest** uses 500 trees with at least 5 seasons per leaf to limit overfitting, and can capture nonlinear effects that ridge cannot.
- **PatchTST** reads the daily September lows and highs instead of monthly summaries, so it could in principle find patterns such as a sudden cold snap. With 8-day patches it uses the last 24 days of the month as three patches, passed through a small transformer (2 layers, 4 attention heads, model width 32, dropout 0.2).

We trained PatchTST with AdamW for 40 epochs on the first 44 seasons and used the next 10 (2003 to 2012) as a validation set, keeping the weights with the lowest validation loss so that the test seasons never influenced training. The baseline, ridge and random forest used all 54 pre-test seasons.

![PatchTST validation loss by epoch](validation_loss.png)

## Results and Interpretation

We scored each model on the 13 test seasons with mean absolute error (MAE), the average number of days a prediction is off, and root mean squared error (RMSE), which punishes large misses more heavily.

| Model | MAE (days) | RMSE (days) |
| --- | --- | --- |
| PatchTST | 11.90 | 15.92 |
| Baseline | 12.00 | 15.62 |
| Ridge | 12.03 | 15.61 |
| Random forest | 12.21 | 16.42 |

![Actual and predicted first snowfall, test seasons](test_predictions.png)

PatchTST had the lowest MAE, beating the baseline by 0.10 days, ridge regression by 0.13 days and the random forest by 0.31 days. Its RMSE, however, was higher than both the baseline and ridge, so it made some larger misses. With only 13 test seasons, gaps of a day or less are not meaningful, so in practice no model beat simply predicting the historical average. Every model missed a typical season by about 12 days.

The plot shows why. Ridge sits almost exactly on the baseline, consistent with cross-validation shrinking its coefficients toward zero. The random forest and PatchTST vary more from year to year, but their movements do not reliably follow the actual dates, and none of the models comes close to the very late 2021 season.

### 2026-27 forecast

For the live forecast, we refit ridge and the random forest on all 67 past seasons, took the baseline as the average of all 67, and used the already trained PatchTST. Each model received only September 2026 data.

| Model | Predicted days after Oct 1 | Predicted date | Error (days early) |
| --- | --- | --- | --- |
| Baseline | 47.1 | Nov 17 | 26.9 |
| Ridge | 47.3 | Nov 17 | 26.7 |
| Random forest | 44.3 | Nov 14 | 29.7 |
| PatchTST | 43.5 | Nov 14 | 30.5 |

The first measurable snow at O’Hare was 0.2 inches on December 14, 2026 (74 days after October 1). It was the latest first snowfall of any amount on record, and the fourth-latest first measurable snowfall.

A likely reason for the miss is El Niño. A very strong event developed this year, and El Niño winters tend to bring warmer, drier weather to the Chicago area. Fall 2026 was O’Hare’s second-warmest on record, 5.5°F above normal. Our models receive only local September temperatures and rainfall, so they have no direct information about ocean conditions in the Pacific. Adding an El Niño feature would help test this, although events this strong are rare in our 67 seasons.

### Why is September a weak predictor?

- The timing gap is large. The first snow usually arrives in mid-to-late November, and the patterns that drive it, such as the position of the jet stream, can change completely after September.
- September is still warm in Chicago, so its temperatures say little about when nights will fall below freezing two months later.
- September is a transition month in which summer patterns are breaking down, making its weather noisy.
- The first snow depends on a single storm arriving on a cold enough day, which adds a large random component.

## Conclusion and Next Steps

Across a baseline, two classic machine learning models and a transformer, no approach meaningfully improved on the historical average for predicting O’Hare’s first snowfall from September weather. The 2026-27 forecast made this limitation concrete: every model predicted a near-average date and was about four weeks early. A more complex model cannot make up for inputs that are only weakly related to the target, and a simple baseline is essential for judging whether a model has learned anything.

Next steps:

- Add climate indices as features, especially the Oceanic Niño Index and the Arctic Oscillation.
- Add October weather to shorten the forecast gap.
- Use rolling cross-validation across many seasons instead of one 13-season test set.
- Reframe the task as classification, such as whether the first snow comes before or after Thanksgiving.
- Audit seasons with missing snowfall values, which can make a first snow appear later than it was.

## References

- NOAA National Centers for Environmental Information. Global Historical Climatology Network daily summaries, station USW00094846 (Chicago O’Hare International Airport).
- National Weather Service Chicago (2026, December 1). [November and Meteorological Fall 2026 Climate Summaries](https://www.weather.gov/lot/NovemberFall2026).
- Struett, D. (2026, December 14). [First snow of season hits Chicago, setting record](https://chicago.suntimes.com/weather/2026/12/14/first-snow-record). *Chicago Sun-Times*.
- Wetli, P. (2026, December 14). [With first flakes this winter, Chicago sets new record for latest first snowfall](https://news.wttw.com/2026/12/14/first-flakes-winter-chicago-sets-new-record-latest-first-snowfall). *WTTW News*.
- World Meteorological Organization (2026, December 3). El Niño/La Niña Update.
