# Earthquake Data ETL Pipeline, EDA, Web App and ML Pipeline

I pull a month of worldwide earthquake data from the USGS API, clean and validate it
with pandas and Pydantic, save it to CSV, explore it with matplotlib and seaborn,
and show the results in a small web dashboard. A scikit-learn pipeline then tries
to predict an earthquake's magnitude from its depth and location (Project 2).

**Data source:** https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_month.geojson

## How it fits together

    USGS API -> extract.py -> transform.py -> load.py -> eda.py
                 raw JSON      clean + check    CSV + JSON   charts
                                                    |
                                                    +--> web/ (dashboard)
                                                    +--> ml.py (Project 2: ML pipeline)

| File | What it does |
|------|--------------|
| `config.py` | URLs and file paths in one place, read from the `.env` file |
| `.env` | Local settings (loaded by `config.py`, never committed to git) |
| `.env.example` | Template to copy when someone starts from a fresh clone |
| `extract.py` | Calls the API and keeps a raw JSON copy |
| `models.py` | Pydantic model with the rules each earthquake must pass |
| `transform.py` | Cleans the data with pandas, then validates every row |
| `load.py` | Writes the clean CSV and a JSON file for the web app |
| `eda.py` | Prints a summary and saves 5 charts |
| `ml.py` | Project 2: trains a scikit-learn pipeline to predict magnitude |
| `export_model.py` | Project 2: unpacks the trained pipeline into `web/data/ml_model.json` so the browser can run it |
| `main.py` | Runs everything in order |
| `web/` | The dashboard + the prediction panel (plain HTML, CSS and JavaScript) |
| `model/` | Where the trained model is saved (`.joblib`, git-ignored) |

## Run the pipeline

    pip install -r requirements.txt
    python main.py

### Settings and the .env file

All settings live in `.env`, a plain text file that `config.py` reads through
`python-dotenv`. The USGS API is public, so there are no secrets in this
project - the `.env` only holds the API link and the output file paths.
Change a value there (or in `.env.example`, the copy-friendly template) and
re-run `python main.py`; no code needs to be touched. `.gitignore` excludes
`.env`, so if you ever add an API key to it, it will not end up on GitHub.

Outputs: `data/earthquakes_clean.csv`, `charts/*.png`, `web/data/earthquakes.json`,
`model/earthquake_model.joblib`, `data/ml_results.json` and `web/data/ml_model.json`.

## Project 2: the machine learning part

`ml.py` (also Step 5 of `python main.py`, or run it alone with `python ml.py`)
trains a model to answer one question: how strong is an earthquake, given only
its depth, latitude, longitude and region?

- **One Pipeline for everything.** A `ColumnTransformer` fills gaps in the numbers
  with the median, scales them, and one-hot encodes the region column; a
  `RandomForestRegressor` sits behind it in the same sklearn `Pipeline`, so the
  exact same preparation runs during tuning, testing and any future prediction.
- **Cross-validated hyperparameter search.** `GridSearchCV` tries 8 combinations
  (number of trees, tree depth, minimum leaf size) with 3-fold cross-validation
  on the training set only, picking the best by mean absolute error.
- **Held-out test set.** 20% of the rows are put aside before anything else
  happens and scored exactly once at the end, with MAE, RMSE and R-squared.
- Outputs: the trained pipeline (`model/earthquake_model.joblib`), the settings
  and scores (`data/ml_results.json`) and `charts/6_predicted_vs_actual.png`.
- **Using the saved model later:** load it with `joblib.load("model/earthquake_model.joblib")`
  and call `.predict()` on a pandas DataFrame with the columns
  `depth_km`, `latitude`, `longitude`, `region` - the pipeline does all the
  preprocessing for you.
- **The model runs in the web app too.** `export_model.py` (Step 6 of `main.py`)
  unpacks the fitted pipeline into plain JSON - imputer medians, scaler
  parameters, the region-to-column mapping and all 100 trees
  (`web/data/ml_model.json`, ~6 MB, compressed to ~2 MB in transit).
  `web/ml_predict.js` replays the exact same preparation in JavaScript:
  median-impute, scale, one-hot encode, then average the trees. It gives the
  same numbers as the Python model - verified row by row against `joblib`
  predictions, including missing depths (imputed), rare regions (infrequent
  bucket) and regions the model has never seen (ignored). The page therefore
  has a live prediction panel: type any spot on Earth, or borrow a real
  earthquake, and the browser predicts its magnitude - no server involved.
- An honest warning: magnitude mostly depends on the seismic energy released,
  not on where a quake happens, so expect modest scores. The point of the
  project is the pipeline and the method, not the accuracy.

## Run the web app

The site is static, so any simple server works:

    cd web
    python -m http.server 8000

then open http://localhost:8000. The page uses `web/data/earthquakes.json` when it
exists (made by the pipeline). If the file is missing, it loads the live USGS feed instead,
and the **Reload live data** button always fetches fresh data.

## Deploy on Vercel

1. Push this folder to GitHub (commit both `web/data/earthquakes.json` and
   `web/data/ml_model.json` so the site shows the pipeline's data and the
   browser-side predictions).
2. In Vercel choose **Add New > Project** and import the repo.
3. Leave the framework as "Other". `vercel.json` already points the output to `web/`, so there is no build step.

## What the dashboard shows

Magnitude distribution, top regions, earthquakes per day, depth vs magnitude,
a world map of every earthquake, and a table of the strongest ones with a tsunami
filter - plus the model's own guess next to each real magnitude.

## What the machine-learning part shows

Scroll down (or jump to `#ml`) for the Project 2 section: a prediction panel
where you can enter depth, latitude, longitude and region and get a magnitude
from the trained pipeline, a model card with the test scores and the winning
GridSearchCV hyperparameters, a feature-importance chart, the predicted-vs-actual
scatter from the held-out test set, and a small diagram of how the one
end-to-end pipeline fits together.

The model file downloads in the background; if `web/data/ml_model.json` is
missing, everything above still works and the section simply shows a note.

**Technologies:** Python, Requests, Pandas, Pydantic, CSV, Matplotlib, Seaborn, scikit-learn (Pipeline, ColumnTransformer, GridSearchCV, RandomForest), Joblib, HTML/CSS/JavaScript, Chart.js
