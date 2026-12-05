# Hip moment estimation during level walking

Jayson Baggett · University of Florida · BME 6938

These three scripts compare IMUs, actuator encoders and combined inputs for right hip moment estimation. They measure offline prediction error. Fewer features do not establish faster control or acceptable assistance.

## Dataset and attribution

Dean D. Molinaro prepared the original dataset at the Georgia Institute of Technology. The associated study was conducted by Dean D. Molinaro, Inseung Kang and Aaron J. Young. The [Georgia Tech EPIC Lab](https://www.epic.gatech.edu/estimating-human-joint-moments-unifies-exoskeleton-control-reducing-user-effort/) provides background on the recordings.


* **Dataset.** Molinaro, D. (2024). *Estimating human joint moments unifies exoskeleton control and reduces user effort*. Dryad. [Dataset and original documentation](https://doi.org/10.5061/dryad.8kprr4xsv).
* **Publication.** Molinaro, D. D., Kang, I., \& Young, A. J. (2024). Estimating human joint moments unifies exoskeleton control, reducing user effort. *Science Robotics*. [Article](https://doi.org/10.1126/scirobotics.adi8852).

Dryad distributes the original data under the [CC0 1.0 public domain dedication](https://creativecommons.org/publicdomain/zero/1.0/). This dedication applies to the source data. The project code and report are separate works.

## What each stage does

1. Preparation shuffles participants with seed 42 before assigning 12/4/4 to training, validation and testing. It processes sorted level-walking trials separately at 200 Hz. Each 40-sample window advances one sample and predicts the final right hip moment in N·m/kg. Each channel contributes its last value, mean, population SD, minimum, maximum and last minus first value. All configurations use identical valid windows. Only training data fit the Ridge scalers.
2. Training evaluates 14 Ridge penalties and four forest settings per sensor set. Each forest uses 50 bootstrap trees, square-root feature sampling and seed 42. Depth is 10 or 20 and minimum leaf size is 20 or 100. Each participant contributes one RMSE and one MAE. Only mean validation RMSE selects settings and the overall winner. Exact ties retain the first candidate in script order. The manifest records the selection before testing. The exploratory shared Ridge penalty of 10 was considered after the original test results were reviewed. This reproduction saves the identical training fit from the grid. It cannot override selection.
3. Testing loads frozen fits. Table 3 uses exploratory Ridge and tuned forests. Table 4 compares both Ridge approaches. Validation summary files use tuned fits. Test summary files follow Table 3. Files ending in all\_fits.csv distinguish both approaches. For compatibility, internal IDs imu, encoder\_only and encoder mean IMUs, encoders and both, respectively.

