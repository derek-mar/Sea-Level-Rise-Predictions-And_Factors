Introduction:
This project explores which climate and human-driven factors best predict global mean sea level rise to help inform environmental policy.
Using historical sea level records alongside chemical emissions, temperature, and glacier data from 1880 to 2023, the analysis starts with a simple
time-based baseline before moving to multi-driver modeling. Initial exploration shows that global sea levels have risen roughly 10 inches
since 1880 and are accelerating, while a basic time-only regression explains 97.6% of historical variance (R² = 0.976). However, because
time is not a physical cause and the real-world drivers all trend tightly together, more rigorous modeling is needed to isolate actionable
policy targets.

Data Description:
The baseline model uses NOAA PSL's monthly global sea level dataset spanning 1900 to 2018 (1,428 observations). To investigate actual climate
drivers, the project expands to a 144-year annual dataset (1880–2023) prepared via src/data_prep.py. The target variable comes from US EPA
Climate Indicators, splicing CSIRO tide-gauge reconstructions (through 2013) with NOAA satellite altimetry (after 2013, shifted by 0.17 inches
to align over their 1993–2013 overlap). Candidate predictors combine NASA GISTEMP global temperature anomalies and Our World in Data records
for population, methane, nitrous oxide, and cumulative CO2 by source (coal, oil, gas, cement, and land use) across 1880–2023, alongside modern
series for NOAA Mauna Loa atmospheric CO2 (1959–2023) and WGMS glacier cumulative mass balance (1956–2023).

Models and Methods:
To establish a benchmark, a simple linear regression was fit on the NOAA monthly series using date converted into approximate
monthly increments as the sole input. Exploratory analysis on the EPA annual dataset then examines historical rise rates across eras and
evaluates candidate predictors using pairwise correlations and Variance Inflation Factors (VIF), where values above 10 flag severe
multicollinearity. To move beyond in-sample time trends, the workflow transitions to later modeling physical drivers using a
chronological train/test split with 2000–2023 held out for testing.

Results and Interpretation:
The time-only linear regression achieved an R² of 0.976 and an MSE of 14.08, showing that sea level rise was roughly linear over the 1900–2018
window. Because it was evaluated on its training data, however, this score does not reflect true forecasting ability, nor does it explain what
drives the rise. Exploratory analysis of the 1880–2023 EPA series reveals that sea level rise is clearly speeding up, climbing from an average
of 0.99 mm/yr (1880–1929) to 1.71 mm/yr (1930–1979) and 2.82 mm/yr (1980–2023). Meanwhile, all ten candidate drivers trend strongly over the
same period—nine moving positively with temperature and glacier mass balance moving negatively—pushing correlations near 1 and showing that
simple correlation cannot separate individual driver effects.

Conclusion and Next Steps:
While a simple time trend captures the historical upward trajectory of global sea levels, understanding this accelerating rise requires shifting
from date-based baselines to physical and human-based drivers. Future modeling should include retesting the time-trend baseline on
the EPA dataset over the 2000–2023 test split, fitting multi-driver models that address heavy multicollinearity, and translating the strongest
out-of-sample predictors into targeted environmental policy recommendations.
