# Predicting First-Time NBA All-Stars Among Mid-Tier-Salary Players

**MIS 545 team project, University of Arizona (Fall 2026)**

**[Try the live app](https://nba-allstar.streamlit.app/)**

Which NBA players who have never been All-Stars, and who are paid between the 25th and 75th salary percentiles, will earn their **first All-Star selection in the next two seasons**? This repository holds the full analysis notebook, its results and data, and a Streamlit app that lets you explore the predictions.

## Repository contents

| Path | What it is |
|---|---|
| `notebook/NBA_First_Time_AllStar_Prediction.ipynb` | The complete analysis in one notebook: data download, cleaning and merging, feasibility audit, model training and tuning, test evaluation, SHAP, walk-forward backtest, salary analysis, and saving the model with joblib. Runs top to bottom in Google Colab (Runtime → Run all, about 5–8 minutes). |
| `notebook/NBA_First_Time_AllStar_Prediction_with_outputs.ipynb` | The same notebook, already run, with every table and chart shown |
| `results/` | Test metrics, the full validation grid, test-set predictions, SHAP plots and feasibility audit tables |
| `data/raw/` | The six source CSVs as downloaded (Basketball-Reference and salary data) |
| `data/processed/player_seasons.csv` | The modeling table: one row per player per season, 2000–2024 |
| `streamlit_app.py`, `nba_model.joblib` | The Streamlit app and the saved model bundle it loads |
| `pyproject.toml`, `uv.lock` | App dependencies (managed with uv) |

## Method in brief

- **Data:** Basketball-Reference player statistics, All-Star selections and draft history (via [sumitrodatta/bball-reference-datasets](https://github.com/sumitrodatta/bball-reference-datasets)), linked to season salaries (via [gabriel1200/site_Data](https://github.com/gabriel1200/site_Data)); 97.7% of player-seasons have a matched salary.
- **Outcome:** a player with no All-Star selection through season *t* whose first selection is in season *t*+1 or *t*+2.
- **Features (10):** age, minutes, points, usage %, true shooting %, assist %, free-throw attempts, BPM, WS/48 and the change in BPM from the previous season.
- **Design:** chronological split with gap seasons (train 2000–2015, validate 2017–2019, test 2021–2024); logistic regression, random forest and gradient boosting with balanced class weights.

## Key results (test seasons 2021–2024, mid-tier band, base rate 2.4%)

| Model | ROC-AUC | PR-AUC | Precision@10 |
|---|---|---|---|
| Logistic Regression | 0.977 | 0.558 | 0.400 |
| Random Forest | 0.970 | 0.498 | 0.375 |
| Gradient Boosting | 0.976 | 0.594 | 0.400 |

About 4 of each season's 10 highest-ranked mid-tier players became first-time All-Stars, against a 2.4% base rate. In a walk-forward backtest over 2006–2024, average top-10 hit rates were 35–41% across the three models, against about 3% for random picks. The strongest predictors (SHAP) are free-throw attempts, minutes, age and points.

## Run the app locally

```bash
uv sync
uv run streamlit run streamlit_app.py
```

## Data sources

- Basketball-Reference.com, compiled by S. Datta: https://github.com/sumitrodatta/bball-reference-datasets
- NBA salaries, compiled by gabriel1200: https://github.com/gabriel1200/site_Data
