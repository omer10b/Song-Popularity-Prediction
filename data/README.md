# Track input data

The supplied `Songs Popularity prediction` notebook loads `liked_songs.csv`
in cell 11. Its saved outputs describe the input. Use your copy of the CSV in
`data/` or provide its path with `--csv`. The notebook also references an older
songs dataset in a Markdown cell. The recorded model cells split the
`liked_songs.csv` data.

| Numeric feature | Meaning |
| --- | --- |
| `danceability` | Suitability for dancing |
| `energy` | Perceived intensity |
| `loudness` | Track loudness |
| `speechiness` | Presence of spoken words |
| `acousticness` | Acoustic character |
| `instrumentalness` | Instrumental character |
| `valence` | Musical positiveness |
| `tempo` | Tempo |
| `duration_ms` | Duration in milliseconds |

For training, include the target column `liked` with both values `0` and `1`.
The package imputes an empty feature cell with a mean from the training split.
In cell 35, the notebook excludes `key`, `time_signature`, `mode`, and `liveness`.

This synthetic row illustrates the prediction schema.

~~~csv
danceability,energy,loudness,speechiness,acousticness,instrumentalness,valence,tempo,duration_ms
0.60,0.71,-7.2,0.05,0.20,0.03,0.55,112,210000
~~~

Cell 15 records 195 rows and 14 columns. Cell 19 reports no exact duplicate
rows. Cell 23 reports 15 missing values before imputation. Cell indices are
zero-based.
