# Song Popularity Prediction

This project classifies the binary `liked` label from track audio features.
It compares k-nearest neighbors (KNN) and Random Forest using scikit-learn,
with pandas for CSV input and Joblib for local model storage. Here,
“popularity” refers to the label in the original dataset.

The saved notebook reports **98.31% test accuracy** for Random Forest at
maximum depth 3 and **96.15%** for KNN with five neighbors. The runs used
different test splits. [Original results](results/README.md)

## Data and pipeline

The notebook loads `liked_songs.csv` and shows **195 rows and 14 columns**.
The classifier uses nine numeric audio features. The [data guide](data/README.md)
lists the schema and how to provide your copy of the CSV.

~~~mermaid
flowchart TD
    CSV["Labeled track features"] --> Split["Stratified split"]
    Split --> Fit["Fit imputer, scaler, and classifier"]
    Split --> Test["Test partition"]
    Fit --> Evaluate["Score classifier and majority baseline"]
    Test --> Evaluate
    Fit --> Save["Save fitted pipeline for prediction"]
~~~

The notebook fills gaps with feature means and applies min-max scaling
before splitting. Its sweeps use the reported test partitions to pick
the number of neighbors or maximum tree depth. Those scores describe the
small study dataset under that procedure.

The Python package fits imputation, scaling, and the selected classifier
on the training partition. Use `--seed`, `--test-size`, `--neighbors`, and
`--max-depth` to specify an experiment. A local run returns the model
metrics and a most-frequent-label baseline.

## Install and run

Use Python 3.11 or 3.12.

~~~bash
git clone https://github.com/omer10b/Song-Popularity-Prediction.git
cd Song-Popularity-Prediction
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
~~~

On Windows PowerShell, use `.\.venv\Scripts\Activate.ps1` to activate the
environment. Place your copy of `liked_songs.csv` in `data/`.

~~~bash
song-popularity train --csv data/liked_songs.csv --model random-forest --max-depth 3
song-popularity train --csv data/liked_songs.csv --model knn --neighbors 5 --test-size 0.4 --model-out artifacts/knn.joblib
song-popularity predict --csv data/new_tracks.csv --artifact artifacts/song-popularity.joblib
~~~

The prediction command returns a JSON object with a `liked` array in CSV
row order. Use trusted Joblib files. Training on the original observations
requires the source CSV.

## Repository layout

| Path | Purpose |
| --- | --- |
| [`src/song_popularity/`](src/song_popularity/) | Input validation, training, evaluation, model artifacts, and CLI |
| [`data/`](data/README.md) | CSV schema and source notes |
| [`results/`](results/README.md) | Saved notebook scores, parameter sweeps, and evaluation limitations |
| [`tests/`](tests/) | Tests with synthetic track fixtures |
| [`.github/workflows/`](.github/workflows/) | GitHub Actions for Python 3.11 and 3.12 |

Run `python -m unittest discover -s tests -v` to check the package. Integrate
feature and documentation branches through `develop`, and merge reviewed
changes into `main`.

Original notebook by Omer Breslav. The repository is published without a
software license.
