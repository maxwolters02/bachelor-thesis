import numpy as np
import pandas as pd


def _linear_at(target_time, times, values):
    if len(times) < 2:
        return np.nan

    x0, x1 = float(times[0]), float(times[1])
    y0, y1 = float(values[0]), float(values[1])

    if x0 == x1:
        return np.nan

    return y0 + (target_time - x0) * (y1 - y0) / (x1 - x0)


def insert_switch_support_point(freq_data, value_col, time_col="Time_Relative_s", target_time=0):
    before = freq_data[freq_data[time_col] < target_time].tail(2)
    if len(before) < 2:
        return freq_data[[time_col, value_col]].dropna().sort_values(time_col)

    switch_value = _linear_at(
        target_time,
        before[time_col].to_numpy(),
        before[value_col].to_numpy(),
    )

    support_points = freq_data[[time_col, value_col]].dropna().copy()
    support_points = support_points[~np.isclose(support_points[time_col], target_time)]
    support_points = pd.concat(
        [
            support_points,
            pd.DataFrame({time_col: [float(target_time)], value_col: [switch_value]}),
        ],
        ignore_index=True,
    )
    support_points = support_points.sort_values(time_col)
    return support_points.groupby(time_col, as_index=False)[value_col].mean()
