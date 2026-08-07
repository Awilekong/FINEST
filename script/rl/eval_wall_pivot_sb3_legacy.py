import argparse
from datetime import datetime,timezone
from pathlib import Path

import cv2
import numpy as np
import mujoco
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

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


def wall_pivot_eval_config(config: dict) -> dict:
    options = config.get("eval")
    if isinstance(options, dict):
        return dict(options)
    return dict(config)


def box_yaw_deg(env: PandaWallPivotRLEnv) -> float:
    box_id = env.model.body("pivot_box").id
    rot = env.data.xmat[box_id].reshape(3,3)
    return float(np.rad2deg(np.arctan2(rot[1,0],rot[0,0])))


def parse_camera_id(value: str) -> int | str:
    try:
        return int(value)
    except ValueError:
        return value


def smoothstep(phase: float) -> float:
    phase = float(np.clip(phase,0.0,1.0))
    return 3.0 * phase ** 2 - 2.0 * phase ** 3


def lerp_quat(start_quat: np.ndarray,target_quat: np.ndarray,alpha: float) -> np.ndarray:
    start = np.asarray(start_quat,dtype=np.float64)
    target = np.asarray(target_quat,dtype=np.float64)
    if np.dot(start,target) < 0.0:
        target = -target
    quat = (1.0 - alpha) * start + alpha * target
    norm = np.linalg.norm(quat)
    return start.copy() if norm < 1e-8 else quat / norm


def overlay_eval_panel(frame: np.ndarray, info: dict, force_history: list[np.ndarray], torque_history: list[np.ndarray]) -> np.ndarray:
    image = frame.copy()
    height,width = image.shape[:2]
    panel_width = min(340,width - 20)
    panel_height = min(306,height - 20)
    x0 = 12
    y0 = height - panel_height - 12
    overlay = image.copy()
    cv2.rectangle(overlay,(x0,y0),(x0 + panel_width,y0 + panel_height),(20,20,20),-1)
    image = cv2.addWeighted(overlay,0.65,image,0.35,0.0)
    theta_deg = float(np.rad2deg(info.get("theta",np.pi / 2)))
    wrist_force = np.asarray(info.get("wrist_force",np.zeros(3)),dtype=np.float64)
    wrist_torque = np.asarray(info.get("wrist_torque",np.zeros(3)),dtype=np.float64)
    rows = [
        f"theta: {theta_deg:6.2f} deg",
        f"Fxyz: {wrist_force[0]:6.1f} {wrist_force[1]:6.1f} {wrist_force[2]:6.1f} N",
        f"Txyz: {wrist_torque[0]:6.2f} {wrist_torque[1]:6.2f} {wrist_torque[2]:6.2f} Nm",
        f"|F|: {float(np.linalg.norm(wrist_force)):6.2f} N  |T|: {float(np.linalg.norm(wrist_torque)):5.2f} Nm",
        f"f_box: {float(info.get('finger_box_edge_force',0.0)):6.2f} N",
        f"align: {float(info.get('contact_direction_alignment',0.0)):6.3f}",
        f"gap:   {1000.0 * float(info.get('wall_gap',0.0)):6.2f} mm",
        f"box_y: {1000.0 * float(info.get('box_y_abs',0.0)):6.2f} mm",
    ]
    for index,row in enumerate(rows):
        cv2.putText(image,row,(x0 + 10,y0 + 22 + index * 17),cv2.FONT_HERSHEY_SIMPLEX,0.42,(235,235,235),1,cv2.LINE_AA)
    plot_x0 = x0 + 10
    force_plot_y0 = y0 + 154
    torque_plot_y0 = y0 + 232
    plot_w = panel_width - 20
    plot_h = 56
    cv2.putText(image,"Fxyz / N",(plot_x0,force_plot_y0 - 5),cv2.FONT_HERSHEY_SIMPLEX,0.36,(235,235,235),1,cv2.LINE_AA)
    cv2.rectangle(image,(plot_x0,force_plot_y0),(plot_x0 + plot_w,force_plot_y0 + plot_h),(245,245,245),1)
    cv2.line(image,(plot_x0,force_plot_y0 + plot_h // 2),(plot_x0 + plot_w,force_plot_y0 + plot_h // 2),(120,120,120),1,cv2.LINE_AA)
    cv2.putText(image,"Txyz / Nm",(plot_x0,torque_plot_y0 - 5),cv2.FONT_HERSHEY_SIMPLEX,0.36,(235,235,235),1,cv2.LINE_AA)
    cv2.rectangle(image,(plot_x0,torque_plot_y0),(plot_x0 + plot_w,torque_plot_y0 + plot_h),(245,245,245),1)
    cv2.line(image,(plot_x0,torque_plot_y0 + plot_h // 2),(plot_x0 + plot_w,torque_plot_y0 + plot_h // 2),(120,120,120),1,cv2.LINE_AA)
    cv2.putText(image,"x",(plot_x0 + 88,force_plot_y0 - 5),cv2.FONT_HERSHEY_SIMPLEX,0.36,(255,80,80),1,cv2.LINE_AA)
    cv2.putText(image,"y",(plot_x0 + 104,force_plot_y0 - 5),cv2.FONT_HERSHEY_SIMPLEX,0.36,(80,255,80),1,cv2.LINE_AA)
    cv2.putText(image,"z",(plot_x0 + 120,force_plot_y0 - 5),cv2.FONT_HERSHEY_SIMPLEX,0.36,(80,170,255),1,cv2.LINE_AA)
    cv2.putText(image,"x",(plot_x0 + 88,torque_plot_y0 - 5),cv2.FONT_HERSHEY_SIMPLEX,0.36,(255,80,80),1,cv2.LINE_AA)
    cv2.putText(image,"y",(plot_x0 + 104,torque_plot_y0 - 5),cv2.FONT_HERSHEY_SIMPLEX,0.36,(80,255,80),1,cv2.LINE_AA)
    cv2.putText(image,"z",(plot_x0 + 120,torque_plot_y0 - 5),cv2.FONT_HERSHEY_SIMPLEX,0.36,(80,170,255),1,cv2.LINE_AA)
    def draw_series(values: list[np.ndarray],scale: float,base_y: int) -> None:
        clipped = values[-plot_w:]
        if len(clipped) < 2:
            return
        history = np.asarray(clipped,dtype=np.float64).reshape(-1,3)
        colors = [(255,80,80),(80,255,80),(80,170,255)]
        for component,color in enumerate(colors):
            pts = []
            for idx,value in enumerate(history[:,component]):
                x = plot_x0 + int(idx * plot_w / max(len(history) - 1,1))
                y = base_y + plot_h // 2 - int(np.clip(value / scale,-1.0,1.0) * (plot_h // 2 - 2))
                pts.append([x,y])
            cv2.polylines(image,[np.asarray(pts,dtype=np.int32)],False,color,1,cv2.LINE_AA)
    draw_series(force_history,50.0,force_plot_y0)
    draw_series(torque_history,2.0,torque_plot_y0)
    return image


def write_reset_motion(raw_env: PandaWallPivotRLEnv, video_writer, info: dict, force_history: list[np.ndarray], torque_history: list[np.ndarray], overlay_wrench: bool, lift_height: float, lift_steps: int, return_steps: int, hold_steps: int) -> None:
    start_pos = raw_env.data.mocap_pos[raw_env._mocap_id].copy()
    start_quat = raw_env.data.mocap_quat[raw_env._mocap_id].copy()
    lift_pos = start_pos + np.array([0.0,0.0,lift_height],dtype=np.float64)
    reset_pos = raw_env._initial_target_pos.copy()
    reset_quat = raw_env._initial_target_quat.copy()
    segments = [(start_pos,lift_pos,start_quat,start_quat,max(1,lift_steps)),(lift_pos,reset_pos,start_quat,reset_quat,max(1,return_steps)),(reset_pos,reset_pos,reset_quat,reset_quat,max(0,hold_steps))]
    for pos_a,pos_b,quat_a,quat_b,steps in segments:
        for step in range(steps):
            alpha = smoothstep((step + 1) / steps) if steps > 0 else 1.0
            raw_env.data.mocap_pos[raw_env._mocap_id] = pos_a + alpha * (pos_b - pos_a)
            raw_env.data.mocap_quat[raw_env._mocap_id] = lerp_quat(quat_a,quat_b,alpha)
            raw_env.data.ctrl[raw_env._panda_ctrl_ids] = raw_env._compute_arm_torque()
            mujoco.mj_step(raw_env.model,raw_env.data)
            raw_env._enforce_gripper_lock()
            wrist_wrench = raw_env._wrist_wrench()
            info["wrist_force"] = wrist_wrench[:3].copy()
            info["wrist_torque"] = wrist_wrench[3:].copy()
            info["force_norm"] = float(np.linalg.norm(wrist_wrench[:3]))
            force_history.append(wrist_wrench[:3].copy())
            torque_history.append(wrist_wrench[3:].copy())
            frame = raw_env.render()
            video_writer.write_frame(overlay_eval_panel(frame,info,force_history,torque_history) if overlay_wrench else frame)
    raw_env._target_pos = raw_env.data.mocap_pos[raw_env._mocap_id].copy()
    raw_env._target_quat = raw_env.data.mocap_quat[raw_env._mocap_id].copy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir",type=Path,default=Path("logs/wall_pivot_curriculum/exp_e53a_gap10_fast_xz080_from_e52a_500k"))
    parser.add_argument("--environment-config",type=Path,default=Path("config/wall_pivot/V1/e53a/environment.yaml"))
    parser.add_argument("--eval-config",type=Path,default=Path("config/wall_pivot/V1/e53a/eval.yaml"))
    parser.add_argument("--episodes",type=int)
    parser.add_argument("--max-steps",type=int)
    parser.add_argument("--seed",type=int)
    parser.add_argument("--model-path",type=Path)
    parser.add_argument("--vecnormalize-path",type=Path)
    parser.add_argument("--output-dir",type=Path,default=Path("logs/wall_pivot_curriculum/exp_e53a_gap10_fast_xz080_from_e52a_500k/eval_videos"))
    parser.add_argument("--camera-id",type=parse_camera_id,default=2)
    parser.add_argument("--fps",type=int,default=30)
    parser.add_argument("--overlay-wrench",action="store_true")
    parser.add_argument("--position-action-max",type=float,nargs=3)
    parser.add_argument("--initial-height-offset",type=float)
    parser.add_argument("--manual-stage2",type=float,nargs=3,metavar=("DX","DZ","PITCH_DEG"))
    parser.add_argument("--manual-stage2-steps",type=int,default=1500)
    parser.add_argument("--post-done-steps",type=int,default=0)
    parser.add_argument("--post-success-reset",action="store_true")
    parser.add_argument("--reset-lift-height",type=float,default=0.08)
    parser.add_argument("--reset-lift-steps",type=int,default=120)
    parser.add_argument("--reset-return-steps",type=int,default=180)
    parser.add_argument("--reset-hold-steps",type=int,default=60)
    args = parser.parse_args()
    environment_config = wall_pivot_environment_config(load_yaml(args.environment_config))
    if args.position_action_max is not None:
        environment_config["position_action_max"] = args.position_action_max
    if args.initial_height_offset is not None:
        environment_config["initial_height_offset"] = args.initial_height_offset
    eval_config = wall_pivot_eval_config(load_yaml(args.eval_config))
    episodes = args.episodes if args.episodes is not None else eval_config["episodes"]
    max_steps = args.max_steps if args.max_steps is not None else eval_config["max_steps"]
    seed = args.seed if args.seed is not None else eval_config["seed"]
    model_path = args.model_path if args.model_path is not None else args.run_dir / "model.zip"
    vecnormalize_path = args.vecnormalize_path if args.vecnormalize_path is not None else args.run_dir / "vecnormalize.pkl"
    environment_config["max_episode_steps"] = max_steps + 1 if args.manual_stage2 is not None else max_steps
    evaluation_dir = args.output_dir / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    evaluation_dir.mkdir(parents=True,exist_ok=True)
    raw_env = PandaWallPivotRLEnv(render_mode="rgb_array",render_spec=GymRenderingSpec(camera_id=args.camera_id),**environment_config)
    vec_env = DummyVecEnv([lambda: Monitor(raw_env)])
    vec_env = VecNormalize.load(vecnormalize_path,vec_env)
    vec_env.training = False
    vec_env.norm_reward = False
    model = PPO.load(model_path,env=vec_env,device="cpu")
    successes = 0
    final_angles = []
    max_forces = []
    try:
        for episode in range(episodes):
            observation,_ = raw_env.reset(seed=seed + episode)
            observation = vec_env.normalize_obs(observation[None,:])
            video_path = evaluation_dir / f"episode_{episode:03d}.mp4"
            video_writer = Mp4VideoWriter.create_h264(fps=args.fps,codec="h264",input_pix_fmt="rgb24",crf=21,thread_type="FRAME",thread_count=2)
            video_writer.start(str(video_path))
            max_force = 0.0
            min_theta = 90.0
            max_target_delta = np.full(3,-np.inf,dtype=np.float64)
            min_target_delta = np.full(3,np.inf,dtype=np.float64)
            min_theta_target_delta = np.zeros(3,dtype=np.float64)
            hand_box_contact = False
            finger_box_contact = False
            hand_box_max_penetration = 0.0
            finger_box_max_penetration = 0.0
            min_finger_edge_margin = np.inf
            min_finger_dominant_edge_margin = np.inf
            wall_contact_count = 0
            step_count = 0
            max_abs_box_y = 0.0
            max_abs_box_yaw = 0.0
            max_wall_gap = 0.0
            force_history = []
            torque_history = []
            info = {"success":False,"theta":np.pi / 2,"force_norm":0.0,"wrist_force":np.zeros(3,dtype=np.float64),"wrist_torque":np.zeros(3,dtype=np.float64)}
            try:
                initial_frame = raw_env.render()
                video_writer.write_frame(overlay_eval_panel(initial_frame,info,force_history,torque_history) if args.overlay_wrench else initial_frame)
                for _ in range(max_steps):
                    action,_ = model.predict(observation,deterministic=eval_config["deterministic"])
                    next_observation,_,terminated,truncated,info = raw_env.step(action[0])
                    observation = vec_env.normalize_obs(next_observation[None,:])
                    step_count += 1
                    wrist_wrench = raw_env._wrist_wrench()
                    info["wrist_force"] = wrist_wrench[:3].copy()
                    info["wrist_torque"] = wrist_wrench[3:].copy()
                    force_history.append(wrist_wrench[:3].copy())
                    torque_history.append(wrist_wrench[3:].copy())
                    wall_contact_count += int(bool(info["wall_contact"]))
                    box_id = raw_env.model.body("pivot_box").id
                    max_abs_box_y = max(max_abs_box_y,abs(float(raw_env.data.xpos[box_id,1])))
                    max_abs_box_yaw = max(max_abs_box_yaw,abs(box_yaw_deg(raw_env)))
                    max_wall_gap = max(max_wall_gap,float(info.get("wall_gap",0.0)))
                    max_force = max(max_force,float(info["force_norm"]))
                    hand_box_contact = hand_box_contact or bool(info["hand_box_contact"])
                    finger_box_contact = finger_box_contact or bool(info["finger_box_contact"])
                    hand_box_max_penetration = max(hand_box_max_penetration,float(info["hand_box_max_penetration"]))
                    finger_box_max_penetration = max(finger_box_max_penetration,float(info["finger_box_max_penetration"]))
                    if info.get("finger_box_min_edge_margin") is not None:
                        min_finger_edge_margin = min(min_finger_edge_margin,float(info["finger_box_min_edge_margin"]))
                    if info.get("finger_box_edge_margin") is not None:
                        min_finger_dominant_edge_margin = min(min_finger_dominant_edge_margin,float(info["finger_box_edge_margin"]))
                    theta_deg = float(np.rad2deg(info["theta"]))
                    target_delta = np.asarray(info["target_delta"],dtype=np.float64)
                    if theta_deg < min_theta:
                        min_theta = theta_deg
                        min_theta_target_delta = target_delta.copy()
                    max_target_delta = np.maximum(max_target_delta,target_delta)
                    min_target_delta = np.minimum(min_target_delta,target_delta)
                    frame = raw_env.render()
                    video_writer.write_frame(overlay_eval_panel(frame,info,force_history,torque_history) if args.overlay_wrench else frame)
                    if terminated or truncated:
                        for _ in range(args.post_done_steps):
                            raw_env.data.ctrl[raw_env._panda_ctrl_ids] = raw_env._compute_arm_torque()
                            mujoco.mj_step(raw_env.model,raw_env.data)
                            raw_env._enforce_gripper_lock()
                            wrist_wrench = raw_env._wrist_wrench()
                            info["wrist_force"] = wrist_wrench[:3].copy()
                            info["wrist_torque"] = wrist_wrench[3:].copy()
                            force_history.append(wrist_wrench[:3].copy())
                            torque_history.append(wrist_wrench[3:].copy())
                            frame = raw_env.render()
                            video_writer.write_frame(overlay_eval_panel(frame,info,force_history,torque_history) if args.overlay_wrench else frame)
                        if args.post_success_reset and bool(info.get("success",False)):
                            write_reset_motion(raw_env,video_writer,info,force_history,torque_history,args.overlay_wrench,args.reset_lift_height,args.reset_lift_steps,args.reset_return_steps,args.reset_hold_steps)
                        break
                if args.manual_stage2 is not None and not info["success"]:
                    dx,dz,pitch_deg = args.manual_stage2
                    start_pos = raw_env.data.mocap_pos[raw_env._mocap_id].copy()
                    start_quat = raw_env.data.mocap_quat[raw_env._mocap_id].copy()
                    target_pos = start_pos + np.array([dx,0.0,dz],dtype=np.float64)
                    manual_success = False
                    for step in range(args.manual_stage2_steps):
                        phase = (step + 1) / args.manual_stage2_steps
                        alpha = 3.0 * phase ** 2 - 2.0 * phase ** 3
                        raw_env.data.mocap_pos[raw_env._mocap_id] = start_pos + alpha * (target_pos - start_pos)
                        raw_env.data.mocap_quat[raw_env._mocap_id] = raw_env._rotate_ee_pitch(start_quat,alpha * np.deg2rad(pitch_deg))
                        raw_env.data.ctrl[raw_env._panda_ctrl_ids] = raw_env._compute_arm_torque()
                        mujoco.mj_step(raw_env.model,raw_env.data)
                        raw_env._enforce_gripper_lock()
                        theta_deg = float(np.rad2deg(raw_env._box_vertical_angle()))
                        if theta_deg < min_theta:
                            min_theta = theta_deg
                            min_theta_target_delta = raw_env.data.mocap_pos[raw_env._mocap_id] - raw_env._initial_target_pos
                        max_force = max(max_force,float(np.linalg.norm(raw_env._wrist_wrench()[:3])))
                        if step % 10 == 0:
                            video_writer.write_frame(raw_env.render())
                        if raw_env._check_success():
                            manual_success = True
                            break
                    table_contact,wall_contact = raw_env._pivot_contacts()
                    surface_distance,_ = raw_env._robot_facing_box_face()
                    info = {**info,"success":manual_success or raw_env._check_success(),"theta":raw_env._box_vertical_angle(),"table_contact":table_contact,"wall_contact":wall_contact,"surface_distance":surface_distance}
            finally:
                video_writer.stop()
            successes += int(info["success"])
            final_angles.append(float(np.rad2deg(info["theta"])))
            max_forces.append(max_force)
            wall_contact_ratio = wall_contact_count / max(1,step_count)
            final_box_id = raw_env.model.body("pivot_box").id
            final_box_y = float(raw_env.data.xpos[final_box_id,1])
            final_box_yaw = box_yaw_deg(raw_env)
            edge_margin_text = "none" if not np.isfinite(min_finger_edge_margin) else f"{1000.0 * min_finger_edge_margin:.3f}"
            dominant_edge_margin_text = "none" if not np.isfinite(min_finger_dominant_edge_margin) else f"{1000.0 * min_finger_dominant_edge_margin:.3f}"
            print(f"episode={episode} success={info['success']} steps={step_count} min_theta_deg={min_theta:.3f} min_theta_target_delta={min_theta_target_delta.round(4).tolist()} final_theta_deg={final_angles[-1]:.3f} max_force={max_force:.3f} min_target_delta={min_target_delta.round(4).tolist()} max_target_delta={max_target_delta.round(4).tolist()} table_contact={info['table_contact']} wall_contact={info['wall_contact']} wall_contact_ratio={wall_contact_ratio:.3f} wall_gap={float(info.get('wall_gap',0.0)):.4f} max_wall_gap={max_wall_gap:.4f} final_box_y={final_box_y:.4f} max_abs_box_y={max_abs_box_y:.4f} final_box_yaw_deg={final_box_yaw:.3f} max_abs_box_yaw_deg={max_abs_box_yaw:.3f} hand_box_contact={hand_box_contact} finger_box_contact={finger_box_contact} hand_box_max_penetration_mm={1000.0 * hand_box_max_penetration:.3f} finger_box_max_penetration_mm={1000.0 * finger_box_max_penetration:.3f} min_finger_edge_margin_mm={edge_margin_text} min_finger_dominant_edge_margin_mm={dominant_edge_margin_text} surface_distance={info['surface_distance']:.4f} video={video_path}")
    finally:
        vec_env.close()
    print(f"success_rate={successes / episodes:.3f} mean_final_theta_deg={np.mean(final_angles):.3f} mean_max_force={np.mean(max_forces):.3f}")


if __name__ == "__main__":
    main()
