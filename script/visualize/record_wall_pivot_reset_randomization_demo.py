import argparse
from datetime import datetime,timezone
from pathlib import Path

import cv2
import numpy as np
import yaml

from benchmark.video_writer import Mp4VideoWriter
from envs.tasks.wall_pivot import PandaWallPivotRLEnv
from envs._base_env import GymRenderingSpec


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


def parse_camera_id(value: str) -> int | str:
    try:
        return int(value)
    except ValueError:
        return value


def box_yaw_deg(env: PandaWallPivotRLEnv) -> float:
    box_id = env.model.body("pivot_box").id
    rot = env.data.xmat[box_id].reshape(3,3)
    return float(np.rad2deg(np.arctan2(rot[1,0],rot[0,0])))


def overlay_text(frame: np.ndarray,title: str,mode: str,box_y_mm: float,theta_deg: float,yaw_deg: float,requested_value: float) -> np.ndarray:
    image = frame.copy()
    cv2.rectangle(image,(8,8),(360,116),(20,20,20),-1)
    requested_label = "requested box_y" if mode == "box_y" else "requested yaw"
    requested_unit = "mm" if mode == "box_y" else "deg"
    rows = [
        title,
        f"{requested_label}: {requested_value:+6.1f} {requested_unit}",
        f"actual box_y:    {box_y_mm:+6.1f} mm",
        f"theta: {theta_deg:6.2f} deg   yaw: {yaw_deg:7.2f} deg",
        "reset only: no policy action",
    ]
    for index,row in enumerate(rows):
        cv2.putText(image,row,(18,30 + index * 20),cv2.FONT_HERSHEY_SIMPLEX,0.5,(235,235,235),1,cv2.LINE_AA)
    return image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--environment-config",type=Path,default=Path("config/wall_pivot/V1/e53a/environment.yaml"))
    parser.add_argument("--output-dir",type=Path,default=Path("logs/wall_pivot_curriculum/reset_randomization_demo"))
    parser.add_argument("--mode",choices=("box_y","box_yaw"),default="box_y")
    parser.add_argument("--offsets-mm",type=float,nargs="+",default=[-30.0,-20.0,-10.0,0.0,10.0,20.0,30.0])
    parser.add_argument("--yaw-deg",type=float,nargs="+",default=[-15.0,-10.0,-5.0,0.0,5.0,10.0,15.0])
    parser.add_argument("--top-camera-id",type=parse_camera_id,default="top0")
    parser.add_argument("--side-camera-id",type=parse_camera_id,default="wall_pivot_camera")
    parser.add_argument("--fps",type=int,default=30)
    parser.add_argument("--seconds-per-offset",type=float,default=2.0)
    args = parser.parse_args()
    base_config = wall_pivot_environment_config(load_yaml(args.environment_config))
    base_config["curriculum_reset_probability"] = 1.0
    evaluation_dir = args.output_dir / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    evaluation_dir.mkdir(parents=True,exist_ok=True)
    video_path = evaluation_dir / f"reset_{args.mode}_randomization_demo.mp4"
    writer = Mp4VideoWriter.create_h264(fps=args.fps,codec="h264",input_pix_fmt="rgb24",crf=21,thread_type="FRAME",thread_count=2)
    writer.start(str(video_path))
    frames_per_offset = max(1,int(round(args.seconds_per_offset * args.fps)))
    summary_rows = []
    top_env = None
    side_env = None
    try:
        values = args.offsets_mm if args.mode == "box_y" else args.yaw_deg
        for index,value in enumerate(values):
            config = dict(base_config)
            offset_mm = value if args.mode == "box_y" else 0.0
            requested_yaw_deg = 0.0 if args.mode == "box_y" else value
            offset_m = offset_mm / 1000.0
            config["initial_box_lateral_offset_range"] = [offset_m,offset_m]
            config["initial_box_yaw_range_deg"] = [requested_yaw_deg,requested_yaw_deg]
            top_env = PandaWallPivotRLEnv(render_mode="rgb_array",render_spec=GymRenderingSpec(camera_id=args.top_camera_id),**config)
            side_env = PandaWallPivotRLEnv(render_mode="rgb_array",render_spec=GymRenderingSpec(camera_id=args.side_camera_id),**config)
            top_env.reset(seed=1000 + index)
            side_env.reset(seed=1000 + index)
            box_id = top_env.model.body("pivot_box").id
            box_y_mm = float(1000.0 * top_env.data.xpos[box_id,1])
            theta_deg = float(np.rad2deg(top_env._box_vertical_angle()))
            yaw_deg = box_yaw_deg(top_env)
            table_contact,wall_contact = top_env._pivot_contacts()
            summary_rows.append((offset_mm if args.mode == "box_y" else requested_yaw_deg,box_y_mm,theta_deg,yaw_deg,table_contact,wall_contact))
            for _ in range(frames_per_offset):
                top_frame = overlay_text(top_env.render(),"top view",args.mode,box_y_mm,theta_deg,yaw_deg,offset_mm if args.mode == "box_y" else requested_yaw_deg)
                side_frame = overlay_text(side_env.render(),"side view",args.mode,box_y_mm,theta_deg,yaw_deg,offset_mm if args.mode == "box_y" else requested_yaw_deg)
                if top_frame.shape[0] != side_frame.shape[0]:
                    side_frame = cv2.resize(side_frame,(side_frame.shape[1],top_frame.shape[0]))
                frame = np.concatenate([top_frame,side_frame],axis=1)
                writer.write_frame(frame)
            top_env.close()
            side_env.close()
            top_env = None
            side_env = None
    finally:
        writer.stop()
        if top_env is not None:
            top_env.close()
        if side_env is not None:
            side_env.close()
    summary_path = evaluation_dir / f"reset_{args.mode}_randomization_summary.csv"
    with summary_path.open("w",encoding="utf-8") as file:
        file.write("mode,requested_value,actual_box_y_mm,theta_deg,yaw_deg,table_contact,wall_contact\n")
        for row in summary_rows:
            file.write(f"{args.mode},{row[0]:.3f},{row[1]:.3f},{row[2]:.3f},{row[3]:.3f},{int(row[4])},{int(row[5])}\n")
    print(f"video={video_path}")
    print(f"summary={summary_path}")
    for row in summary_rows:
        print(f"mode={args.mode} requested_value={row[0]:+.1f} actual_box_y_mm={row[1]:+.2f} theta_deg={row[2]:.2f} yaw_deg={row[3]:.2f} table_contact={row[4]} wall_contact={row[5]}")


if __name__ == "__main__":
    main()
