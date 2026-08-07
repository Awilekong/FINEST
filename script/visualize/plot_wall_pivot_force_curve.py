import argparse
import csv
from pathlib import Path

import mujoco
import numpy as np
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from envs.tasks.wall_pivot import PandaWallPivotRLEnv


def load_yaml(path: Path) -> dict:
    with path.open("r",encoding="utf-8") as file:
        return yaml.safe_load(file)


def wall_pivot_environment_config(config: dict) -> dict:
    environment = config.get("environment")
    if isinstance(environment, dict):
        wall_pivot = environment.get("wall_pivot")
        if isinstance(wall_pivot, dict):
            return dict(wall_pivot)
    return dict(config)


def phase_for(theta_deg: float,finger_contact: bool,success: bool) -> str:
    if success or theta_deg <= 20.0:
        return "settle"
    if theta_deg <= 60.0:
        return "main_pivot"
    if finger_contact:
        return "contact_start"
    return "approach"


def contiguous_spans(rows: list[dict]) -> list[tuple[str,float,float]]:
    spans = []
    if not rows:
        return spans
    phase = rows[0]["phase"]
    start = rows[0]["time"]
    prev = rows[0]["time"]
    for row in rows[1:]:
        if row["phase"] != phase:
            spans.append((phase,start,prev))
            phase = row["phase"]
            start = row["time"]
        prev = row["time"]
    spans.append((phase,start,prev))
    return spans


def normalize(value: float,lower: float,upper: float,height: float,top: float) -> float:
    if upper <= lower:
        return top + height / 2.0
    return top + height - (value - lower) / (upper - lower) * height


def points_for(rows: list[dict],key: str,t_min: float,t_max: float,y_min: float,y_max: float,left: float,top: float,width: float,height: float) -> str:
    pts = []
    for row in rows:
        x = left + (row["time"] - t_min) / max(t_max - t_min,1e-9) * width
        y = normalize(row[key],y_min,y_max,height,top)
        pts.append(f"{x:.2f},{y:.2f}")
    return " ".join(pts)


def write_svg(rows: list[dict],svg_path: Path) -> None:
    width = 1200
    height = 760
    left = 80
    right = 40
    panel_w = width - left - right
    force_top = 70
    torque_top = 430
    panel_h = 250
    t_min = rows[0]["time"]
    t_max = rows[-1]["time"]
    force_keys = ["fx","fy","fz","force_norm"]
    torque_keys = ["tx","ty","tz"]
    force_values = [row[key] for row in rows for key in force_keys]
    torque_values = [row[key] for row in rows for key in torque_keys]
    force_min = min(min(force_values),0.0)
    force_max = max(force_values)
    torque_min = min(min(torque_values),0.0)
    torque_max = max(torque_values)
    if force_max - force_min < 1e-6:
        force_max += 1.0
    if torque_max - torque_min < 1e-6:
        torque_max += 1.0
    phase_colors = {"approach":"#eef2ff","contact_start":"#fff7ed","main_pivot":"#ecfdf5","settle":"#f5f3ff"}
    line_colors = {"fx":"#2563eb","fy":"#dc2626","fz":"#16a34a","force_norm":"#111827","tx":"#7c3aed","ty":"#ea580c","tz":"#0891b2"}
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">']
    parts.append('<rect width="100%" height="100%" fill="white"/>')
    parts.append('<text x="80" y="32" font-family="monospace" font-size="22">Wall Pivot wrist wrench over time</text>')
    for name,top,y_min,y_max,label in [("force",force_top,force_min,force_max,"Force / N"),("torque",torque_top,torque_min,torque_max,"Torque / N m")]:
        parts.append(f'<rect x="{left}" y="{top}" width="{panel_w}" height="{panel_h}" fill="white" stroke="#d1d5db"/>')
        for phase,start,end in contiguous_spans(rows):
            x = left + (start - t_min) / max(t_max - t_min,1e-9) * panel_w
            w = max((end - start) / max(t_max - t_min,1e-9) * panel_w,1.0)
            parts.append(f'<rect x="{x:.2f}" y="{top}" width="{w:.2f}" height="{panel_h}" fill="{phase_colors.get(phase,"#ffffff")}" opacity="0.55"/>')
        parts.append(f'<line x1="{left}" y1="{top + panel_h}" x2="{left + panel_w}" y2="{top + panel_h}" stroke="#374151"/>')
        parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + panel_h}" stroke="#374151"/>')
        parts.append(f'<text x="16" y="{top + 22}" font-family="monospace" font-size="14">{label}</text>')
        parts.append(f'<text x="{left - 64}" y="{top + 14}" font-family="monospace" font-size="12">{y_max:.2f}</text>')
        parts.append(f'<text x="{left - 64}" y="{top + panel_h}" font-family="monospace" font-size="12">{y_min:.2f}</text>')
    for key in force_keys:
        parts.append(f'<polyline points="{points_for(rows,key,t_min,t_max,force_min,force_max,left,force_top,panel_w,panel_h)}" fill="none" stroke="{line_colors[key]}" stroke-width="2"/>')
    for key in torque_keys:
        parts.append(f'<polyline points="{points_for(rows,key,t_min,t_max,torque_min,torque_max,left,torque_top,panel_w,panel_h)}" fill="none" stroke="{line_colors[key]}" stroke-width="2"/>')
    legend_x = 760
    legend_y = 28
    for index,key in enumerate(force_keys + torque_keys):
        x = legend_x + (index % 4) * 105
        y = legend_y + (index // 4) * 22
        parts.append(f'<line x1="{x}" y1="{y}" x2="{x + 24}" y2="{y}" stroke="{line_colors[key]}" stroke-width="3"/>')
        parts.append(f'<text x="{x + 30}" y="{y + 4}" font-family="monospace" font-size="13">{key}</text>')
    phase_legend_y = 704
    x = 80
    for phase,color in phase_colors.items():
        parts.append(f'<rect x="{x}" y="{phase_legend_y}" width="28" height="14" fill="{color}" stroke="#d1d5db"/>')
        parts.append(f'<text x="{x + 34}" y="{phase_legend_y + 12}" font-family="monospace" font-size="13">{phase}</text>')
        x += 190
    parts.append(f'<text x="{left}" y="382" font-family="monospace" font-size="13">time: {t_min:.2f}s to {t_max:.2f}s</text>')
    parts.append("</svg>")
    svg_path.write_text("\n".join(parts),encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--environment-config",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--episode",type=int,default=0)
    parser.add_argument("--max-steps",type=int,default=750)
    parser.add_argument("--seed",type=int,default=0)
    parser.add_argument("--model-path",type=Path)
    parser.add_argument("--vecnormalize-path",type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    environment_config = wall_pivot_environment_config(load_yaml(args.environment_config))
    environment_config["max_episode_steps"] = args.max_steps
    model_path = args.model_path if args.model_path is not None else args.run_dir / "model.zip"
    vecnormalize_path = args.vecnormalize_path if args.vecnormalize_path is not None else args.run_dir / "vecnormalize.pkl"
    raw_env = PandaWallPivotRLEnv(render_mode="rgb_array",**environment_config)
    vec_env = DummyVecEnv([lambda: Monitor(raw_env)])
    vec_env = VecNormalize.load(vecnormalize_path,vec_env)
    vec_env.training = False
    vec_env.norm_reward = False
    model = PPO.load(model_path,env=vec_env,device="cpu")
    rows = []
    try:
        observation,_ = raw_env.reset(seed=args.seed + args.episode)
        observation = vec_env.normalize_obs(observation[None,:])
        for step in range(args.max_steps):
            action,_ = model.predict(observation,deterministic=True)
            next_observation,_,terminated,truncated,info = raw_env.step(action[0])
            observation = vec_env.normalize_obs(next_observation[None,:])
            wrench = raw_env._wrist_wrench()
            theta_deg = float(np.rad2deg(info["theta"]))
            row = {
                "step": step + 1,
                "time": (step + 1) * raw_env.control_dt,
                "fx": float(wrench[0]),
                "fy": float(wrench[1]),
                "fz": float(wrench[2]),
                "tx": float(wrench[3]),
                "ty": float(wrench[4]),
                "tz": float(wrench[5]),
                "force_norm": float(np.linalg.norm(wrench[:3])),
                "torque_norm": float(np.linalg.norm(wrench[3:])),
                "theta_deg": theta_deg,
                "finger_contact": bool(info["finger_box_contact"]),
                "wall_contact": bool(info["wall_contact"]),
                "table_contact": bool(info["table_contact"]),
                "success": bool(info["success"]),
            }
            row["phase"] = phase_for(theta_deg,row["finger_contact"],row["success"])
            rows.append(row)
            if terminated or truncated:
                break
    finally:
        vec_env.close()
    csv_path = args.output_dir / f"episode_{args.episode:03d}_wrench.csv"
    svg_path = args.output_dir / f"episode_{args.episode:03d}_wrench.svg"
    with csv_path.open("w",newline="",encoding="utf-8") as file:
        writer = csv.DictWriter(file,fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    write_svg(rows,svg_path)
    print(f"force_curve_csv={csv_path}")
    print(f"force_curve_svg={svg_path}")
    print(f"steps={len(rows)} success={rows[-1]['success']} peak_force={max(row['force_norm'] for row in rows):.3f} peak_torque={max(row['torque_norm'] for row in rows):.3f}")


if __name__ == "__main__":
    main()
