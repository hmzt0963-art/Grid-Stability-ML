import numpy as np
import pandas as pd

TAU = [f"tau{i}" for i in range(1, 5)]
POWER = ["p2", "p3", "p4"]
GAMMA = [f"g{i}" for i in range(1, 5)]
INPUT_COLUMNS = TAU + POWER + GAMMA

RANGES = {
    **{column: (0.5, 10.0) for column in TAU},
    **{column: (-2.0, -0.5) for column in POWER},
    **{column: (0.05, 1.0) for column in GAMMA},
}


def select_inputs(data):
    return pd.DataFrame(data)[INPUT_COLUMNS].astype(float)


def add_features(data):
    out = select_inputs(data)
    for i in range(1, 5):
        out[f"tau_g{i}"] = out[f"tau{i}"] * out[f"g{i}"]
    out["tau_mean"] = out[TAU].mean(axis=1)
    out["g_mean"] = out[GAMMA].mean(axis=1)
    out["g_max"] = out[GAMMA].max(axis=1)
    return out


def validate_inputs(values):
    errors = []
    unknown = sorted(set(values) - set(INPUT_COLUMNS))
    if unknown:
        errors.append(f"Unknown fields: {', '.join(unknown)}.")
    for column in INPUT_COLUMNS:
        value = values.get(column)
        if value is None or (isinstance(value, str) and not value.strip()):
            errors.append(f"{column} is required.")
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            errors.append(f"{column} must be a number.")
            continue
        if not np.isfinite(number):
            errors.append(f"{column} must be a finite number.")
            continue
        low, high = RANGES[column]
        if not low <= number <= high:
            errors.append(f"{column} must be between {low} and {high} (got {number}).")
    return errors
