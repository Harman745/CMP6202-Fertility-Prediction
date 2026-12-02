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

## Follow-up experiments (report Appendix B)
After running all cells in the original notebook, run the following from the repository root:

```sh
python advanced_experiments.py
```

The script requires the derived `data/fertility_model_dataset.csv` produced by the notebook. It checks the 2,894 training and 788 retrospective evaluation rows, and uses expanding-window validation years 2003, 2005 and 2007. It compares hyperparameter grids for Ridge, Random Forest and histogram gradient boosting, three Ridge feature subsets, persistence and linear extrapolation. Model selection uses mean chronological validation MAE only. The 2008–2011 period was already inspected in the original experiment, so the extension is retrospective, not an independent new test.

Saved numerical results from the enhanced project are included in:
- `extension_results/tuning.csv` — reference versus grid-search validation MAE and best parameters.
- `extension_results/ablation.csv` — feature-subset comparison.
- `extension_results/extended_comparison.csv` — validation, training and retrospective scores.
- `extension_results/yearly_errors.csv` — annual error and mean residual.
- `extension_results/selected_model.txt` — selected candidate.

Running the script regenerates those tables, `selected_predictions.csv` and the three Appendix B graphs (`validation_comparison.png`, `residuals.png`, `yearly_mae.png`). These generated files are not pre-committed. The selected five-feature Ridge model achieved validation MAE 0.0183737643 and retrospective MAE 0.0204365022. The three-lag variant had almost identical validation MAE. The reference Random Forest uses leaf size 1, which is outside the restricted tuning grid (2 or 6).

## AI assistance
OpenAI ChatGPT assisted with project design, Python code (including the follow-up script), analysis, visualisations, interpretation and report drafting. The student should independently run, check and understand the implementation and accurately disclose the assistance in accordance with the coursework requirements.
