import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

import IPython

e = IPython.embed


class EpisodicDataset(torch.utils.data.Dataset):

    def __init__(
        self,
        episode_ids,
        dataset_dir,
        camera_names,
        norm_stats,
        action_horizon,
        image_shape,
    ):
        super().__init__()
        self.episode_ids = episode_ids
        self.dataset_dir = Path(dataset_dir)
        self.camera_names = camera_names
        self.norm_stats = norm_stats
        self.action_horizon = action_horizon
        self.image_shape = tuple(image_shape)
        self.sample_index = []
        # 按照 (episode_index, t) 逐个添加 sample
        for episode_id in self.episode_ids:
            dataset_path = self.dataset_dir / f"episode_{episode_id:06d}.hdf5"
            with h5py.File(dataset_path, "r") as root:
                episode_len = int(root["/action"].shape[0])
            self.sample_index.extend((episode_id, start_ts) for start_ts in range(episode_len))

    def __len__(self):
        return len(self.sample_index)

    def __getitem__(self, index):
        episode_id, start_ts = self.sample_index[index]
        dataset_path = self.dataset_dir / f"episode_{episode_id:06d}.hdf5"
        with h5py.File(dataset_path, "r") as root:
            original_action_shape = root["/action"].shape
            episode_len = original_action_shape[0]
            qpos = np.asarray(root["/observations/qpos"][start_ts], dtype=np.float32)
            wrist_wrench = np.asarray(
                root["/observations/wrist_wrench_processed"][start_ts],
                dtype=np.float32,
            )
            image_dict = dict()
            for cam_name in self.camera_names:
                image = np.asarray(root[f"/observations/images/{cam_name}"][start_ts])
                expected_hwc = (self.image_shape[1], self.image_shape[2], self.image_shape[0])
                if image.shape != expected_hwc or image.dtype != np.uint8:
                    raise ValueError(
                        f"{dataset_path} camera {cam_name} must be uint8 {expected_hwc}, "
                        f"got {image.dtype} {image.shape}"
                    )
                image_dict[cam_name] = image
            action_end = min(start_ts + self.action_horizon, episode_len)
            action = np.asarray(root["/action"][start_ts:action_end], dtype=np.float32)
            action_len = action_end - start_ts

        state = np.concatenate([qpos, wrist_wrench], axis=0) # 拼接 state + force
        if state.shape != self.norm_stats["state_mean"].shape:
            raise ValueError(
                f"{dataset_path} state must have shape {self.norm_stats['state_mean'].shape}, "
                f"got {state.shape}"
            )

        padded_action = np.broadcast_to(
            self.norm_stats["action_mean"],
            (self.action_horizon, action.shape[1]),
        ).astype(np.float32, copy=True)
        padded_action[:action_len] = action
        is_pad = np.ones(self.action_horizon, dtype=bool)
        is_pad[:action_len] = False

        # new axis for different cameras
        all_cam_images = []
        for cam_name in self.camera_names:
            all_cam_images.append(image_dict[cam_name])
        all_cam_images = np.stack(all_cam_images, axis=0)

        state = (state - self.norm_stats["state_mean"]) / self.norm_stats["state_std"]
        padded_action = (
            padded_action - self.norm_stats["action_mean"]
        ) / self.norm_stats["action_std"]

        image_data = torch.from_numpy(all_cam_images).float()
        state_data = torch.from_numpy(state).float()
        action_data = torch.from_numpy(padded_action).float()
        is_pad = torch.from_numpy(is_pad).bool()

        # 图像处理
        image_data = torch.einsum("k h w c -> k c h w", image_data)

        image_data = image_data / 255.0

        return image_data, state_data, action_data, is_pad


def get_norm_stats(dataset_dir, episode_ids):
    all_qpos_data = []
    all_wrench_data = []
    all_action_data = []
    dataset_dir = Path(dataset_dir)
    for episode_id in episode_ids:
        dataset_path = dataset_dir / f"episode_{episode_id:06d}.hdf5"
        with h5py.File(dataset_path, "r") as root:
            qpos = np.asarray(root["/observations/qpos"][()], dtype=np.float32)
            wrist_wrench = np.asarray(
                root["/observations/wrist_wrench_processed"][()],
                dtype=np.float32,
            )
            action = np.asarray(root["/action"][()], dtype=np.float32)
        episode_len = action.shape[0]
        if qpos.shape != (episode_len, 7):
            raise ValueError(f"{dataset_path} qpos must have shape {(episode_len, 7)}, got {qpos.shape}")
        if wrist_wrench.shape != (episode_len, 6):
            raise ValueError(
                f"{dataset_path} wrist wrench must have shape {(episode_len, 6)}, "
                f"got {wrist_wrench.shape}"
            )
        if action.shape != (episode_len, 6):
            raise ValueError(
                f"{dataset_path} action must have shape {(episode_len, 6)}, got {action.shape}"
            )
        all_qpos_data.append(qpos)
        all_wrench_data.append(wrist_wrench)
        all_action_data.append(action)

    all_qpos_data = np.concatenate(all_qpos_data, axis=0).astype(np.float32, copy=False)
    all_wrench_data = np.concatenate(all_wrench_data, axis=0).astype(np.float32, copy=False)
    all_action_data = np.concatenate(all_action_data, axis=0).astype(np.float32, copy=False)
    action_mean = all_action_data.mean(axis=0)
    action_std = np.maximum(all_action_data.std(axis=0), 1e-2)
    qpos_mean = all_qpos_data.mean(axis=0)
    qpos_std = np.maximum(all_qpos_data.std(axis=0), 1e-2)
    wrench_mean = all_wrench_data.mean(axis=0)
    wrench_std = np.maximum(all_wrench_data.std(axis=0), 1e-2)
    state_mean = np.concatenate([qpos_mean, wrench_mean], axis=0)
    state_std = np.concatenate([qpos_std, wrench_std], axis=0)

    stats = {
        "action_mean": action_mean,
        "action_std": action_std,
        "qpos_mean": qpos_mean,
        "qpos_std": qpos_std,
        "wrench_mean": wrench_mean,
        "wrench_std": wrench_std,
        "state_mean": state_mean,
        "state_std": state_std,
        "example_state": np.concatenate([all_qpos_data[0], all_wrench_data[0]], axis=0),
        "train_episode_ids": np.asarray(episode_ids, dtype=np.int64),
        "train_step_count": int(all_qpos_data.shape[0]),
    }

    return stats


def load_data(
    dataset_dir,
    camera_names,
    batch_size_train,
    batch_size_val,
    action_horizon,
    image_shape,
    num_workers=0,
):
    dataset_dir = Path(dataset_dir).resolve()
    split_path = dataset_dir.parent / "split.json"
    print(f"\nData from: {dataset_dir}\nSplit from: {split_path}\n")
    with open(split_path, "r", encoding="utf-8") as handle:
        split = json.load(handle)
    available_ids = {
        int(path.stem.removeprefix("episode_"))
        for path in dataset_dir.glob("episode_*.hdf5")
    }
    train_indices = [
        int(item["episode_id"])
        for item in split["episodes"]
        if item["split"] == "train" and int(item["episode_id"]) in available_ids
    ]
    val_indices = [
        int(item["episode_id"])
        for item in split["episodes"]
        if item["split"] == "validation" and int(item["episode_id"]) in available_ids
    ]
    if not train_indices:
        raise ValueError("Converted ACT data must contain at least one train episode")

    norm_stats = get_norm_stats(dataset_dir, train_indices)

    train_dataset = EpisodicDataset(
        train_indices,
        dataset_dir,
        camera_names,
        norm_stats,
        action_horizon,
        image_shape,
    )
    val_dataset = None
    if val_indices:
        val_dataset = EpisodicDataset(
            val_indices,
            dataset_dir,
            camera_names,
            norm_stats,
            action_horizon,
            image_shape,
        )
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size_train,
        shuffle=True,
        pin_memory=True,
        num_workers=num_workers,
    )
    val_dataloader = None
    if val_dataset is not None:
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=batch_size_val,
            shuffle=False,
            pin_memory=True,
            num_workers=num_workers,
        )

    return train_dataloader, val_dataloader, norm_stats, False


### env utils


def sample_box_pose():
    x_range = [0.0, 0.2]
    y_range = [0.4, 0.6]
    z_range = [0.05, 0.05]

    ranges = np.vstack([x_range, y_range, z_range])
    cube_position = np.random.uniform(ranges[:, 0], ranges[:, 1])

    cube_quat = np.array([1, 0, 0, 0])
    return np.concatenate([cube_position, cube_quat])


def sample_insertion_pose():
    # Peg
    x_range = [0.1, 0.2]
    y_range = [0.4, 0.6]
    z_range = [0.05, 0.05]

    ranges = np.vstack([x_range, y_range, z_range])
    peg_position = np.random.uniform(ranges[:, 0], ranges[:, 1])

    peg_quat = np.array([1, 0, 0, 0])
    peg_pose = np.concatenate([peg_position, peg_quat])

    # Socket
    x_range = [-0.2, -0.1]
    y_range = [0.4, 0.6]
    z_range = [0.05, 0.05]

    ranges = np.vstack([x_range, y_range, z_range])
    socket_position = np.random.uniform(ranges[:, 0], ranges[:, 1])

    socket_quat = np.array([1, 0, 0, 0])
    socket_pose = np.concatenate([socket_position, socket_quat])

    return peg_pose, socket_pose


### helper functions


def compute_dict_mean(epoch_dicts):
    result = {k: None for k in epoch_dicts[0]}
    num_items = len(epoch_dicts)
    for k in result:
        value_sum = 0
        for epoch_dict in epoch_dicts:
            value_sum += epoch_dict[k]
        result[k] = value_sum / num_items
    return result


def detach_dict(d):
    new_d = dict()
    for k, v in d.items():
        new_d[k] = v.detach()
    return new_d


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
