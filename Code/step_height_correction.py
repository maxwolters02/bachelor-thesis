import numpy as np
import pandas as pd


CORRECT_STEP_HEIGHT_ABS_JUMPS = True
STEP_HEIGHT_ABS_JUMP_CORRECTIONS = [
    {"material": "PEI5mgmL", "temperature_c": 70.0, "start_s": 3310.0, "end_s": 3390.0, "fit_window_s": 300.0},
    {"material": "PEI5mgmL", "temperature_c": 80.0, "start_s": 4650.0, "end_s": 4730.0, "fit_window_s": 300.0},
    {"material": "PEI5mgmL", "temperature_c": 90.0, "start_s": 4250.0, "end_s": 4330.0, "fit_window_s": 300.0},
]


def correct_step_height_abs_jumps(df, corrections):
    corrected = df.copy()
    info_rows = []

    for correction in corrections:
        material = correction["material"]
        temperature_c = float(correction["temperature_c"])
        start = float(correction["start_s"])
        end = float(correction["end_s"])
        window = float(correction.get("fit_window_s", 300.0))

        mask = (
            (corrected["Material"] == material)
            & (corrected["Temperature_C"] == temperature_c)
            & (corrected["Mode"] == "Abs")
            & (corrected["observable"] == "delta_eps_real_step_height")
        )
        target = corrected.loc[mask].sort_values("Time_Relative_s")
        if target.empty:
            continue

        pre = target[(target["Time_Relative_s"] >= start - window) & (target["Time_Relative_s"] < start)]
        post = target[(target["Time_Relative_s"] > end) & (target["Time_Relative_s"] <= end + window)]
        if len(pre) < 2 or len(post) < 2:
            info_rows.append({
                "Material": material,
                "Temperature_C": temperature_c,
                "Mode": "Abs",
                "observable": "delta_eps_real_step_height",
                "jump_start_s": start,
                "jump_end_s": end,
                "fit_window_s": window,
                "correction_status": "too_few_points",
            })
            continue

        pre_fit = np.polyfit(pre["Time_Relative_s"], pre["value"], 1)
        post_fit = np.polyfit(post["Time_Relative_s"], post["value"], 1)
        offset = float(np.polyval(post_fit, end) - np.polyval(pre_fit, end))

        ramp_mask = mask & (corrected["Time_Relative_s"] >= start) & (corrected["Time_Relative_s"] <= end)
        after_mask = mask & (corrected["Time_Relative_s"] > end)
        ramp_times = corrected.loc[ramp_mask, "Time_Relative_s"]
        ramp_start_value = float(np.polyval(pre_fit, start))
        ramp_end_value = float(np.polyval(post_fit, end) - offset)
        corrected.loc[ramp_mask, "value"] = np.interp(ramp_times, [start, end], [ramp_start_value, ramp_end_value])
        corrected.loc[after_mask, "value"] = corrected.loc[after_mask, "value"] - offset

        info_rows.append({
            "Material": material,
            "Temperature_C": temperature_c,
            "Mode": "Abs",
            "observable": "delta_eps_real_step_height",
            "jump_start_s": start,
            "jump_end_s": end,
            "fit_window_s": window,
            "subtracted_offset": offset,
            "pre_slope": float(pre_fit[0]),
            "post_slope": float(post_fit[0]),
            "correction_status": "ok",
        })

    return corrected, pd.DataFrame(info_rows)
