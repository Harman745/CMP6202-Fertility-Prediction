# CMP6202 – Historical Fertility Rate Forecasting

One-year-ahead regression of World Bank total fertility rates from a fixed historical statsmodels snapshot.

## Research design
- 3,682 country-year observations, 198 countries.
- Training: 1993–2007 (2,894 rows); holdout: 2008–2011 (788 rows).
- Inputs: lag_1, lag_2, lag_3, delta_1, trend_3.
- Models: Ridge regression, tuned Random Forest, histogram gradient boosting; persistence baseline.
- Expanding-window validation; MAE primary metric.

## Run
1. Install Python 3.11+.
2. In the repository root, run `python -m pip install -r requirements.txt`.
3. Run `jupyter lab`, open ML_Fertility_Prediction.ipynb and select Run All.
4. The notebook recreates the working snapshot, derived data, holdout predictions and six charts, and exports model metrics and feature importance.

The notebook is a clean, output-cleared copy of the original experiment with a source-file normalization step. The original execution metrics are included as CSV files. The generated charts and derived CSV files are not pre-committed; running the notebook creates them.

## Reference results
| Method | Holdout MAE | RMSE | R² |
|---|---:|---:|---:|
| Ridge | 0.0204 | 0.0455 | 0.99908 |
| Random Forest | 0.0253 | 0.0450 | 0.99909 |
| Histogram gradient boosting | 0.0268 | 0.0466 | 0.99903 |
| Persistence | 0.0478 | 0.0639 | 0.99818 |

## Data attribution
World Bank, World Development Indicators, SP.DYN.TFRT.IN (fertility rate, total, births per woman), distributed in statsmodels v0.14.6. CC BY 4.0 (World Bank WDI). Original source:
https://github.com/statsmodels/statsmodels/blob/v0.14.6/statsmodels/datasets/fertility/fertility.csv

Indicator: https://data.worldbank.org/indicator/SP.DYN.TFRT.IN
Licence: https://datacatalog.worldbank.org/public-licenses
Dataset documentation: https://www.statsmodels.org/stable/datasets/generated/fertility.html

Changes: pandas serialization, ISO country filtering, wide-to-long conversion, lag and trend construction, complete-case selection. Historical estimates may be revised; these are not current forecasts.

## AI assistance
OpenAI ChatGPT assisted extensively with project design, code, analysis, figures and prose. The notebook and its outputs must be reviewed and independently verified by the student. The Moodle report contains the AI-use declaration.
