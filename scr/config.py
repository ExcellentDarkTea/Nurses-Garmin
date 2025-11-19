# """Configuration file for the model parameters and settings."""

time_cols = ['unixTimestampInMs', 'id']
# """List of training features.
#     - unixTimestampInMs: Timestamp in milliseconds.
#     - id: Subject identifier.
# """

physiological_cols = ['beatsPerMinute','mean_hr','sdnn','rmssd','pnn50','bbi']
# """List of training features.
#     - beatsPerMinute: Heart rate in beats per minute.
#     - mean_hr: Mean heart rate.
#     - sdnn: Standard deviation of NN intervals.
#     - rmssd: Root mean square of successive differences.
#     - pnn50: Percentage of pairs of successive RR intervals that differ by more than 50 ms.
#     - bbi: Beat-to-beat interval.
# """

TARGET = 'workload' # '[stress]'
# """Target variable for prediction."""

WINDOWS_LIST = [90]
# """Window size for segmenting the timeseries data."""

STEP_LIST = [15]
# """Step size for sliding window segmentation."""

COVERAGE_LIST = [0.2]
# """Coverage ratio for sliding window segmentation."""

# OPTUNA_STUDY = 'Pilot Stress Detection'
# """Name of the Optuna study for hyperparameter tuning."""
