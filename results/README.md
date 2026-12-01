# Original notebook results

The scores are from the saved outputs in `Songs Popularity prediction`.
Precision, recall, and F1 use `liked=1` as the positive class.

| Model | Setting | Test rows | Accuracy | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| KNN | 5 neighbors | 78 | 96.15% | 0.9512 | 0.9750 | 0.9630 |
| Random Forest | Maximum depth 3 | 59 | **98.31%** | 0.9697 | 1.0000 | 0.9846 |

The KNN experiment uses a 40% test split and sweeps neighbor counts from 1 to
20. The Random Forest experiment uses a 30% test split and sweeps tree depths
from 1 to 20. Both splits use `random_state=1`. Several depths tie in the
forest sweep, and the final cell uses the first of those depths, 3.

- Cells 43 and 47 contain the KNN sweep and saved prediction table. Cells
  48–51 print accuracy, recall, precision, and F1.
- Cells 56 and 58 contain the Random Forest sweep and saved prediction
  table. Cells 59–62 print the metrics.
- The test row counts come from the shapes printed in cells 47 and 58. Cell
  indices are zero-based.

The notebook fits preprocessing before the split and uses the test partitions
for parameter selection. It leaves the forest estimator seed unspecified.
The published figures describe the saved runs under those settings.

[Exact saved metrics](recorded-runs.csv) · [Saved parameter sweeps](parameter-sweeps.csv)
