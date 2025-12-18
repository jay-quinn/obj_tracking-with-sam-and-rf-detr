# sam2_pipeline/analysis.py
import json
import numpy as np

def analyze_trajectory_json(traj_json_path):
    with open(traj_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    trajectories = data["trajectories"]
    report = {}

    for obj_id_str, pts in trajectories.items():
        obj_id = int(obj_id_str)
        valid = [(p["cx"], p["cy"]) for p in pts if p.get("cx") is not None and p.get("cy") is not None]
        miss = len(pts) - len(valid)

        if len(valid) >= 2:
            arr = np.array(valid, dtype=float)
            dif = np.diff(arr, axis=0)
            speed = np.sqrt((dif ** 2).sum(axis=1))
            report[obj_id] = {
                "total": len(pts),
                "missing": miss,
                "missing_ratio": miss / max(1, len(pts)),
                "mean_speed_px": float(speed.mean()),
                "max_speed_px": float(speed.max()),
            }
        else:
            report[obj_id] = {
                "total": len(pts),
                "missing": miss,
                "missing_ratio": miss / max(1, len(pts)),
                "mean_speed_px": None,
                "max_speed_px": None,
            }

    return report
