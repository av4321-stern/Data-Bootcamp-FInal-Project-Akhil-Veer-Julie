# Data-Bootcamp-Final-Project-Akhil-Veer-Julie
Introduction

Chicagoans often wonder whether a warm or cold September hints at an early or late first snow. The question also has practical weight: city crews plan road salt and plow staffing ahead of winter, and O'Hare, one of the busiest airports in the country, has to be ready to de-ice planes and clear runways. This project tests the idea by predicting the number of days after October 1 until the first measurable snowfall (at least 0.1 inch) at O'Hare, using only weather observed in September. We compared four models: a training-average baseline, ridge regression, a random forest and PatchTST, a transformer for time series trained from scratch. PatchTST had the lowest mean absolute error (11.90 days), but it beat the baseline (12.00 days) by only a tenth of a day. We then used all four models to forecast the 2026-27 season, and they predicted a first snow between November 14 and 17, 2026. Instead, during a very strong El Niño, Chicago went into mid-December without a single flake at O'Hare, its latest first snow on record. Our main finding is that September weather carries almost no usable signal about the first snow, and that large-scale climate patterns such as El Niño matter far more.

Data Description

The data are NOAA NCEI daily summaries for the O'Hare station (USW00094846), covering January 1, 1959 through June 30, 2026: 24,653 days of minimum and maximum temperature, precipitation and snowfall. Missing values were rare (1 precipitation day and 186 snowfall days). We grouped the days into 67 seasons (1959 to 2025). For each season the target is the days from October 1 to the first snowfall of 0.1 inch or more. The average is 47.1 days (about November 17), with a standard deviation of 16.8 days and a range from 11 days (October 12) to 100 days (January 9).

From each September we built five summary features: mean low (55.2°F on average), mean high (75.4°F), late-September low (the average low of the last seven days), coldest low (40.8°F on average, never below 28°F) and total precipitation (3.3 inches on average, from 0.02 to 13.6 inches). In the training seasons, every feature's correlation with the target was close to zero: 0.03 for mean low, -0.01 for mean high, 0.02 for late-September low, 0.13 for coldest low and -0.06 for precipitation. A correlation this weak means a single feature explains at most about 2 percent of the variation in first-snow dates. This was an early warning that prediction would be hard.

Models and Methods

All code and notebooks are in our GitHub repository (github.com/av4321-stern/Data-Bootcamp-FInal-Project-Akhil-Veer-Julie). A separate module (data.py) loads the data and builds the seasons, while one notebook covers exploration and a second covers modeling. The last 13 seasons (2013 to 2025) were held out as a test set and never used for fitting or tuning. We split by time rather than at random because a real forecast always predicts a future season from past ones.

The baseline predicts the average training-season value for every test season; any useful model has to beat it. Ridge regression standardized the five features and chose its penalty by cross-validation over 20 values from 0.01 to 1,000, which lets it shrink weak coefficients toward zero. The random forest used 500 trees with at least 5 seasons per leaf to limit overfitting, and can capture nonlinear effects that ridge cannot.

PatchTST, unlike the other models, reads the raw daily September series (30 days of daily lows and highs) instead of monthly summaries, so it could in principle find patterns such as a sudden cold snap that a monthly average hides. It splits each month into 8-day patches and passes them through a small transformer (2 layers, 4 attention heads, model width 32, dropout 0.2). We trained it with AdamW for 40 epochs and used the 10 seasons just before the test set as a validation set, keeping the weights with the lowest validation loss so that the test seasons never influenced training.

Results and Interpretation

We scored each model on the 13 test seasons with mean absolute error (MAE), the average number of days a prediction is off, and root mean squared error (RMSE), which punishes large misses more heavily. Table 1 shows the results.

Table 1. Test-set error over the 13 held-out seasons (2013-2025)

Model	MAE (days)	RMSE (days)
PatchTST	11.90	15.92
Baseline	12.00	15.62
Ridge	12.03	15.61
Random forest	12.21	16.42

PatchTST had the lowest MAE, beating the baseline by 0.10 days, ridge regression by 0.13 days and the random forest by 0.31 days. Its RMSE, however, was higher than both the baseline and ridge, so it made a few larger misses. With only 13 test seasons, gaps of a day or less are well within chance, so in practice no model beat simply predicting the historical average. Every model missed a typical season by about 12 days.

The ranking itself is informative. Ridge regression landed on the baseline because, with features this weak, cross-validation shrinks its coefficients toward zero and its predictions toward the mean. The random forest did slightly worse than both, which suggests it fit noise in the 54 training seasons. PatchTST's daily inputs gave it only a fraction of a day's advantage, so they did not reveal a hidden pattern either.

To test the models on a live season, we refit them on all 67 past seasons and gave each one the daily weather from September 2026. The baseline (47.1 days) and ridge (47.3 days) predicted November 17, 2026, and the random forest (44.3 days) and PatchTST (43.5 days) predicted November 14. All four guessed far too early. As of December 13, 2026, O'Hare had recorded no snow at all, not even a trace, breaking the December 5, 1999 record for the latest first snowfall. That puts every forecast at least 26 to 30 days too early, and the miss grows with each day without snow.

The main reason is El Niño. Warming in the equatorial Pacific reached very strong intensity in August through October 2026, and El Niño winters tend to bring warmer, drier weather to the Chicago area. Fall 2026 was O'Hare's second-warmest on record, 5.5°F above normal. Our models cannot see any of this: their only inputs are local September temperatures and rainfall, which say nothing about ocean temperatures thousands of miles away. Even with an El Niño feature, the models would have few examples to learn from, since events this strong appear only a handful of times in 67 seasons.

Beyond El Niño, several reasons explain why September is a weak predictor. First, the timing gap is large: the first snow usually arrives in mid-to-late November, and the patterns that drive it, such as the position of the jet stream, can change completely after September. Second, September is still warm in Chicago, so its temperatures say little about when nights will fall below freezing two months later. Third, September is a transition month in which summer patterns are breaking down, making its weather noisy. Finally, the first snow depends on a single storm arriving on a cold enough day, which adds a large random component.

Conclusion and Next Steps

Across a baseline, two classic machine learning models and a transformer, no approach meaningfully improved on the historical average for predicting O'Hare's first snowfall from September weather. The 2026-27 forecast made this limitation concrete: when a very strong El Niño pushed the first snow to a record late date, every model still predicted a near-average date and missed by about a month. The main lesson is that a more complex model cannot make up for inputs that are only weakly related to the target, and that a simple baseline is essential for judging whether a model has learned anything.

The most important next step is to add climate indices as features, especially an El Niño measure such as the Oceanic Niño Index, along with the Arctic Oscillation. We would also add October weather to shorten the forecast gap, use rolling cross-validation across many seasons instead of one 13-season test set, and try reframing the task as a classification problem, such as whether the first snow comes before or after Thanksgiving.

References

NOAA National Centers for Environmental Information. Global Historical Climatology Network daily summaries, station USW00094846 (Chicago O'Hare International Airport).

Samra, M. (2026, December 6). Chicago officially breaks 27-year record for no snow as 'Super El Niño' shows its strength. Chicago Sun-Times.

World Meteorological Organization. (2026, December 3). El Niño/La Niña Update (November 2026).

Watchers.news. (2026, December). Chicago has yet to record a trace of snow through December 3, a year after its snowiest November day on record (citing NWS Chicago fall 2026 climate review).
