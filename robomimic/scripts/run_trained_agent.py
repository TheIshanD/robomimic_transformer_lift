"""
The main script for evaluating a policy in an environment.

Args:
    agent (str): path to saved checkpoint pth file

    horizon (int): if provided, override maximum horizon of rollout from the one 
        in the checkpoint

    env (str): if provided, override name of env from the one in the checkpoint,
        and use it for rollouts

    render (bool): if flag is provided, use on-screen rendering during rollouts

    video_path (str): if provided, render trajectories to this video file path

    video_skip (int): render frames to a video every @video_skip steps

    camera_names (str or [str]): camera name(s) to use for rendering on-screen or to video

    dataset_path (str): if provided, an hdf5 file will be written at this path with the
        rollout data

    dataset_obs (bool): if flag is provided, and @dataset_path is provided, include 
        possible high-dimensional observations in output dataset hdf5 file (by default,
        observations are excluded and only simulator states are saved).

    seed (int): if provided, set seed for rollouts

Example usage:

    # Evaluate a policy with 50 rollouts of maximum horizon 400 and save the rollouts to a video.
    # Visualize the agentview and wrist cameras during the rollout.
    
    python run_trained_agent.py --agent /path/to/model.pth \
        --n_rollouts 50 --horizon 400 --seed 0 \
        --video_path /path/to/output.mp4 \
        --camera_names agentview robot0_eye_in_hand 

    # Write the 50 agent rollouts to a new dataset hdf5.

    python run_trained_agent.py --agent /path/to/model.pth \
        --n_rollouts 50 --horizon 400 --seed 0 \
        --dataset_path /path/to/output.hdf5 --dataset_obs 

    # Write the 50 agent rollouts to a new dataset hdf5, but exclude the dataset observations
    # since they might be high-dimensional (they can be extracted again using the
    # dataset_states_to_obs.py script).

    python run_trained_agent.py --agent /path/to/model.pth \
        --n_rollouts 50 --horizon 400 --seed 0 \
        --dataset_path /path/to/output.hdf5
"""
import argparse
import json
import h5py
import imageio
import numpy as np
from copy import deepcopy

import time

import matplotlib.pyplot as plt
import seaborn as sns

from robomimic.models import base_nets
import torch

import robomimic
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.torch_utils as TorchUtils
import robomimic.utils.tensor_utils as TensorUtils
import robomimic.utils.obs_utils as ObsUtils
from robomimic.envs.env_base import EnvBase
from robomimic.envs.wrappers import EnvWrapper
from robomimic.algo import RolloutPolicy
def compute_occlusion_map(
    policy, obs, image_key="agentview_image", action_dim=None,
    patch_size=6, stride=3, baseline="mean", smooth=True, sigma=1.0,
    frame_idx=0, save_path=None, batch_occlusions=True, batch_size=32
):
    """
    Compute occlusion sensitivity map for either:
    - a single action dimension (L1 difference), or
    - the whole action vector (L2 difference).

    Args:
        policy: policy callable, maps obs -> action
        obs: dict, includes obs[image_key] with shape [B, H, W, C]
        image_key: str, which image obs to use
        action_dim: int or None, which action dimension to measure.
                    If None, use L2 norm over all action dims.
        patch_size: int, occlusion patch size
        stride: int, occlusion stride
        baseline: str, "zeros", "mean", or "blur"
        smooth: bool, apply Gaussian smoothing to heatmap
        sigma: float, stddev for Gaussian smoothing
        frame_idx: int, which frame in batch to occlude
        save_path: optional str, save overlay visualization
        batch_occlusions: bool, whether to batch multiple occlusions together
        batch_size: int, how many occlusions to batch together
    """
    import numpy as np
    import torch
    import matplotlib.pyplot as plt
    import cv2
    from scipy.ndimage import gaussian_filter

    # Extract the chosen frame (H, W, C)
    img = obs[image_key][frame_idx].copy()
    H, W, C = img.shape

    # Choose occlusion fill strategy
    if baseline == "zeros":
        def make_patch(x): return np.zeros_like(x)
    elif baseline == "mean":
        mean_color = img.mean(axis=(0,1), keepdims=True)
        def make_patch(x): return np.ones_like(x) * mean_color
    elif baseline == "blur":
        def make_patch(x): return cv2.GaussianBlur(x, (patch_size|1, patch_size|1), 0)
    else:
        raise ValueError(f"Unknown baseline {baseline}")

    # Create single-image observation for baseline
    single_obs = {k: v[frame_idx:frame_idx+1] if isinstance(v, np.ndarray) and len(v.shape) > 0 else v 
                  for k, v in obs.items()}

    # Compute baseline action
    with torch.no_grad():
        base_action = policy(ob=single_obs)
    base_action = base_action.squeeze()

    heatmap = np.zeros((H, W), dtype=np.float32)

    # Generate all occlusion positions
    positions = [(i, j) for i in range(0, H - patch_size + 1, stride)
                         for j in range(0, W - patch_size + 1, stride)]

    # Single occlusion loop
    for i, j in positions:
        # Save original patch
        original_patch = single_obs[image_key][0, i:i+patch_size, j:j+patch_size, :].copy()
        
        # Modify in-place
        single_obs[image_key][0, i:i+patch_size, j:j+patch_size, :] = make_patch(original_patch)
        
        # Run inference
        with torch.no_grad():
            occ_action = policy(ob=single_obs)
        occ_action = occ_action.squeeze()
        
        # Restore original patch
        single_obs[image_key][0, i:i+patch_size, j:j+patch_size, :] = original_patch

        # Compute difference
        if action_dim is None:
            # L2 norm over all action dimensions
            diff = np.linalg.norm(base_action - occ_action, ord=2)
        else:
            # Single action dim, absolute difference
            diff = abs(base_action[action_dim] - occ_action[action_dim])

        heatmap[i:i+patch_size, j:j+patch_size] = diff

    # Normalize heatmap
    heatmap -= heatmap.min()
    heatmap /= (heatmap.max() + 1e-8)

    # Smooth if requested
    if smooth:
        heatmap = gaussian_filter(heatmap, sigma=sigma)

    # Save overlay if requested
    if save_path is not None:
        img_norm = img / 255.0 if img.max() > 1.0 else img
        heatmap_resized = cv2.resize(heatmap, (W, H))

        fig, ax = plt.subplots()
        ax.imshow(img_norm)
        heatmap_plot = ax.imshow(heatmap_resized, cmap='jet', alpha=0.5, vmin=0, vmax=1)
        fig.colorbar(heatmap_plot, ax=ax).set_label('Occlusion Sensitivity')
        ax.axis('off')
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
        plt.close(fig)

    return heatmap

def compute_and_save_cam(self, score, x):
    """
    Computes a Grad-CAM heatmap by averaging across all output features,
    and saves an overlay image with a colorbar legend.
    """
    # 1. Loop over every channel in the output feature map
    # print("num features:")
    # print(out.size(1))
    # print(out.shape)

    self.nets.zero_grad()
    score.backward(retain_graph=True)

    # --- Compute Grad-CAM for the current channel ---
    grads = self.gradients[0]        # [C, H, W]
    acts = self.activations[0]       # [C, H, W]
    weights = grads.mean(dim=(1, 2)) # [C]
    cam = torch.relu((weights[:, None, None] * acts).sum(0)) # [H, W]

    # 3. Normalize the final averaged heatmap to a [0, 1] range
    cam -= cam.min()
    cam /= (cam.max() + 1e-8)

    # 4. Save the overlay image with a legend

    # save_path = "../cam_images/image_with_legend.png"

    timestamp_ms = int(time.time() * 1000)

    # Create a unique path. Ex: ../cam_images/worker_12345_1678886400123.png
    save_path = f"../cam_images/{timestamp_ms}.png"

    if save_path is not None:
        import matplotlib.pyplot as plt
        import numpy as np
        import cv2  # Using OpenCV for reliable resizing

        print("saving...")

        # # Prepare the original image for plotting
        # img_to_plot = x[0].cpu().clamp(0, 1).numpy().transpose(1, 2, 0)
        
        # # Resize heatmap to match the image dimensions
        # heatmap_resized = cv2.resize(cam.detach().cpu().numpy(), (img_to_plot.shape[1], img_to_plot.shape[0]))

        # # Create the plot, display the image, and overlay the heatmap
        # fig, ax = plt.subplots()
        # ax.imshow(img_to_plot)
        # heatmap_plot = ax.imshow(heatmap_resized, cmap='jet', alpha=0.5, vmin=0, vmax=1)

        # # Add the colorbar legend
        # fig.colorbar(heatmap_plot, ax=ax).set_label('Activation Intensity')

        # # Clean up and save the final image
        # ax.axis('off')
        # plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
        # plt.close(fig)

def visualize_cam():
    pass
    # print(len(base_nets.GLOBAL_HEATMAP))
    # plt.imshow(base_nets.GLOBAL_HEATMAP, cmap="jet")
    # plt.show()


def plot_head_scalars(head_scalars, metric_name="Metric", out_file=None):
    import matplotlib.pyplot as plt
    import seaborn as sns

    head_scalars = np.array(head_scalars)
    NH = len(head_scalars)
    heads = [f"Head {i}" for i in range(NH)]
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x=heads, y=head_scalars, palette="viridis")
    plt.title(f"{metric_name} per Attention Head", fontsize=14)
    plt.xlabel("Attention Head")
    plt.ylabel(metric_name)
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    if out_file is not None:
        plt.savefig(out_file, dpi=150)
        plt.close()
        print(f"Saved bar chart to {out_file}")
    else:
        plt.show()

def single_step_hitting_distance(ATTENTION_HISTORY, out_dir="./attention_metrics_single_step", smoothing=1e-2):
    """
    Compute single-step hitting distance per head.
    
    Args:
        ATTENTION_HISTORY: list of attention arrays [B, NH, T, T] or tuples containing arrays
        out_dir: directory to save the bar chart
        smoothing: small uniform probability added to attention to avoid trivial rows
    """
    import os
    os.makedirs(out_dir, exist_ok=True)
    
    # Collect valid attention arrays
    att_arrays = []
    for entry in ATTENTION_HISTORY:
        if isinstance(entry, (tuple, list)):
            att_np = entry[-1]
        else:
            att_np = entry
        if hasattr(att_np, "cpu"):
            att_np = att_np.detach().cpu().numpy()
        elif not isinstance(att_np, np.ndarray):
            att_np = np.array(att_np)
        if att_np.ndim != 4:
            continue
        att_arrays.append(att_np)
    
    if len(att_arrays) == 0:
        print("No valid attention arrays found.")
        return
    
    # Crop to min_T
    Ts = [a.shape[-1] for a in att_arrays]
    min_T = min(Ts)
    cropped = [a[..., :min_T, :min_T] for a in att_arrays]
    
    # Stack: [N_entries, B, NH, T, T]
    stacked = np.stack(cropped, axis=0)
    N_entries, B, NH, T, _ = stacked.shape
    print(f"Stacked shape: {stacked.shape}")
    
    metric_per_head = np.zeros(NH)
    
    # Distance matrix [T, T]
    dist_matrix = np.abs(np.arange(T)[:, None] - np.arange(T)[None, :])
    
    for h in range(NH):
        # max across entries → capture potential
        head_data = np.max(stacked[:, :, h, :, :], axis=0)  # [B, T, T]
        
        # Smooth and normalize rows
        head_data = head_data * (1 - smoothing) + smoothing / T
        head_data = head_data / (head_data.sum(axis=-1, keepdims=True) + 1e-12)
        
        avg_dist = 0.0
        for b in range(B):
            P = head_data[b]
            # Expected distance per token
            expected_dist_per_token = np.sum(P * dist_matrix, axis=-1)
            avg_dist += expected_dist_per_token.mean()
        metric_per_head[h] = avg_dist / B
    
    # Plot using your existing function
    out_file = os.path.join(out_dir, "single_step_hitting_distance_per_head.png")
    plot_head_scalars(metric_per_head, metric_name="Single-step Hitting Distance", out_file=out_file)

def average_attention_distance(ATTENTION_HISTORY, out_dir="./attention_metrics"):
    """
    Compute Average Attention Distance per head from ATTENTION_HISTORY and save a bar chart.
    
    Args:
        ATTENTION_HISTORY: list of np.arrays or tuples containing attention arrays [B, NH, T, T]
        out_dir: directory to save the bar chart
    """
    import os
    os.makedirs(out_dir, exist_ok=True)
    
    # Step 1: Collect valid attention arrays
    att_arrays = []
    for entry in ATTENTION_HISTORY:
        if isinstance(entry, (tuple, list)):
            att_np = entry[-1]
        else:
            att_np = entry

        if hasattr(att_np, "cpu"):
            att_np = att_np.detach().cpu().numpy()
        elif not isinstance(att_np, np.ndarray):
            att_np = np.array(att_np)

        if att_np.ndim != 4:
            continue
        att_arrays.append(att_np)

    if len(att_arrays) == 0:
        print("No valid attention arrays found.")
        return

    # Step 2: Crop all arrays to min_T
    Ts = [a.shape[-1] for a in att_arrays]
    min_T = min(Ts)
    cropped = [a[..., :min_T, :min_T] for a in att_arrays]

    # Step 3: Stack into [N_entries, B, NH, T, T]
    stacked = np.stack(cropped, axis=0)
    N_entries, B, NH, T, _ = stacked.shape
    print(f"Stacked shape: {stacked.shape}")

    # Step 4: Compute average attention distance per head
    avg_dist_per_head = np.zeros(NH)
    for h in range(NH):
        # head_data shape: [N_entries, B, T, T]
        head_data = stacked[:, :, h, :, :]  
        # normalize row-wise over last axis (keys)
        head_data = head_data / (head_data.sum(axis=-1, keepdims=True) + 1e-12)
        
        # distance matrix [T, T]
        dist_matrix = np.abs(np.arange(T)[:, None] - np.arange(T)[None, :])
        
        # Broadcast dist_matrix to match head_data shape: [1,1,T,T]
        dist_matrix_b = dist_matrix[None, None, :, :]
        
        # Elementwise multiply and then take mean over all axes
        expected_dist = np.mean(head_data * dist_matrix_b)
        
        # Should now be a scalar
        avg_dist_per_head[h] = expected_dist

    # Step 5: Plot using previous function
    out_file = os.path.join(out_dir, "avg_attention_distance_per_head.png")
    plot_head_scalars(avg_dist_per_head, metric_name="Average Attention Distance", out_file=out_file)

def long_range_max_per_token(ATTENTION_HISTORY, out_dir="./attention_metrics_max_token"):
    """
    Compute a long-range dependency metric per head using the per-token max-attended key.
    For each token, find the key with the maximum attention (across N entries),
    compute its distance from the current token, then average across tokens and batch.
    
    Args:
        ATTENTION_HISTORY: list of attention arrays [B, NH, T, T] or tuples containing arrays
        out_dir: directory to save the bar chart
    """
    import os
    os.makedirs(out_dir, exist_ok=True)
    
    # Step 1: Collect valid attention arrays
    att_arrays = []
    for entry in ATTENTION_HISTORY:
        if isinstance(entry, (tuple, list)):
            att_np = entry[-1]
        else:
            att_np = entry

        if hasattr(att_np, "cpu"):
            att_np = att_np.detach().cpu().numpy()
        elif not isinstance(att_np, np.ndarray):
            att_np = np.array(att_np)

        if att_np.ndim != 4:
            continue
        att_arrays.append(att_np)

    if len(att_arrays) == 0:
        print("No valid attention arrays found.")
        return

    # Step 2: Crop all arrays to min_T
    Ts = [a.shape[-1] for a in att_arrays]
    min_T = min(Ts)
    cropped = [a[..., :min_T, :min_T] for a in att_arrays]

    # Step 3: Stack into [N_entries, B, NH, T, T]
    stacked = np.stack(cropped, axis=0)
    N_entries, B, NH, T, _ = stacked.shape
    print(f"Stacked shape: {stacked.shape}")

    # Step 4: Compute max over entries per head
    max_att_per_head = np.max(stacked, axis=0)  # shape [B, NH, T, T]

    # Step 5: Compute per-token max distance
    max_distance_metric = np.zeros(NH)
    for h in range(NH):
        head_data = max_att_per_head[:, h, :, :]  # [B, T, T]
        # Row normalization (optional, ensures proper probabilities)
        head_data = head_data / (head_data.sum(axis=-1, keepdims=True) + 1e-12)
        
        # Find the key with maximum attention per token (row-wise argmax)
        max_keys = np.argmax(head_data, axis=-1)  # shape [B, T]
        
        # Compute distance from query token to max-attended key
        token_indices = np.arange(T)[None, :]   # shape [1, T] for broadcasting
        distances = np.abs(max_keys - token_indices)  # [B, T]
        
        # Average over batch and tokens
        max_distance_metric[h] = distances.mean()

    # Step 6: Plot using existing function
    out_file = os.path.join(out_dir, "long_range_max_per_token.png")
    plot_head_scalars(max_distance_metric, metric_name="Max-Attention Distance", out_file=out_file)

def visualize_attention():
    # --------------------
    # Attention visualization collection & plotting
    # --------------------
    try:
        # adjust this import path if your transformers module is elsewhere
        from robomimic.models import transformers as transformers_mod
    except Exception as e:
        print("Could not import transformers module for attention visualization:", e)
        transformers_mod = None

    if transformers_mod is not None and hasattr(transformers_mod, "ATTENTION_HISTORY"):
        ATTENTION_HISTORY = transformers_mod.ATTENTION_HISTORY
        print("Found global ATTENTION_HISTORY with {} entries.".format(len(ATTENTION_HISTORY)))

        average_attention_distance(ATTENTION_HISTORY, out_dir="./attention_metrics")
        long_range_max_per_token(ATTENTION_HISTORY, out_dir="./attention_metrics_max")
        single_step_hitting_distance(ATTENTION_HISTORY, out_dir="./attention_metrics_hitting_time")

        # Normalize the stored entries into a list of numpy arrays of shape [B, NH, T, T]
        att_arrays = []
        for entry in ATTENTION_HISTORY:
            # allow either raw arrays or (tag, array) tuples
            if isinstance(entry, (tuple, list)):
                att_np = entry[-1]
            else:
                att_np = entry

            # ensure numpy
            if hasattr(att_np, "cpu"):
                att_np = att_np.detach().cpu().numpy()
            elif not isinstance(att_np, np.ndarray):
                att_np = np.array(att_np)

            # Expect att_np shape [B, NH, T, T]; sanity check
            if att_np.ndim != 4:
                print("Skipping ATTENTION_HISTORY entry with unexpected ndim:", att_np.ndim)
                continue
            att_arrays.append(att_np)

        if len(att_arrays) == 0:
            print("No valid attention arrays found in ATTENTION_HISTORY.")
        else:
            # Crop all arrays to minimum T (in case some rollouts had different lengths)
            Ts = [a.shape[-1] for a in att_arrays]
            min_T = min(Ts)
            if any(t != min_T for t in Ts):
                print("Found variable T across attention entries. Cropping all to min_T =", min_T)
            cropped = [a[..., :min_T, :min_T] for a in att_arrays]

            # Stack into shape [N_entries, B, NH, T, T]
            stacked = np.stack(cropped, axis=0)
            NH = stacked.shape[2]
            T = stacked.shape[3]
            print("Stacked attention shape:", stacked.shape)

            # Compute mean and max across entries and batch dimension
            mean_att = np.mean(stacked, axis=(0, 1))  # shape [NH, T, T]
            max_att = np.max(stacked, axis=(0, 1))    # shape [NH, T, T]

            print("Mean attention shape per head:", mean_att.shape)
            print("Max attention shape per head:", max_att.shape)

            # Create output directories
            import os
            base_out_dir = getattr(args, "attention_out_dir", "./attention_plots")
            mean_dir = os.path.join(base_out_dir, "mean")
            max_dir = os.path.join(base_out_dir, "max")
            os.makedirs(mean_dir, exist_ok=True)
            os.makedirs(max_dir, exist_ok=True)

            def plot_heads(att_data, out_dir, prefix):
                # Create time step labels
                time_labels = [f"t{i}" for i in range(T)]
                
                for h in range(NH):
                    plt.figure(figsize=(8, 6))
                    sns.heatmap(att_data[h], 
                              square=True, 
                              xticklabels=time_labels, 
                              yticklabels=time_labels,
                              cbar_kws={'label': 'Attention Weight'})
                    plt.title(f"{prefix} Attention Weights - Head {h} (First Layer Only)\n(Query vs Key Time Steps)")
                    plt.xlabel("time step")
                    plt.ylabel("time step")
                    plt.xticks(rotation=45)
                    plt.yticks(rotation=0)
                    fname = os.path.join(out_dir, f"{prefix.lower()}_attention_head_{h}.png")
                    plt.savefig(fname, bbox_inches="tight", dpi=150)
                    plt.close()
                    print("Wrote", fname)

                # Combined plot with custom 3-3-2 layout
                rows = 3
                cols = 3
                fig, axes = plt.subplots(rows, cols, figsize=(12, 12))
                
                # Create a shared colorbar
                vmin = np.min(att_data)
                vmax = np.max(att_data)
                
                # Plot attention heads in 3-3-2 pattern
                for h in range(NH):
                    if h < 6:  # First two rows (3 heads each)
                        row = h // 3
                        col = h % 3
                        ax = axes[row, col]
                    elif h < 8:  # Third row (2 heads)
                        row = 2
                        col = h - 6
                        ax = axes[row, col]
                    else:
                        break
                    
                    im = sns.heatmap(att_data[h], 
                                   ax=ax, 
                                   cbar=False, 
                                   xticklabels=time_labels, 
                                   yticklabels=time_labels,
                                   vmin=vmin, vmax=vmax)
                    ax.set_title(f"Head {h}\n(First Layer)")
                    ax.set_xlabel("time step")
                    ax.set_ylabel("time step")
                    ax.tick_params(axis='x', rotation=45)
                    ax.tick_params(axis='y', rotation=0)
                
                # Hide unused subplots in the third row
                if NH < 8:
                    axes[2, 2].axis("off")
                
                # Add a main title and shared colorbar with proper spacing
                fig.suptitle(f'{prefix} Attention Weights - First Layer Only\n(Query vs Key Time Steps)', fontsize=16, y=0.98)
                fig.subplots_adjust(right=0.85, top=0.88, hspace=0.4, wspace=0.3)
                cbar_ax = fig.add_axes([0.88, 0.15, 0.02, 0.7])
                cbar = fig.colorbar(im.get_children()[0], cax=cbar_ax)
                cbar.set_label('Attention Weight', rotation=270, labelpad=20)
                
                combined_fname = os.path.join(out_dir, f"{prefix.lower()}_attention_all_heads.png")
                plt.savefig(combined_fname, bbox_inches="tight", dpi=150)
                plt.close()
                print("Wrote", combined_fname)

            # Plot mean and max separately
            plot_heads(mean_att, mean_dir, "Mean")
            plot_heads(max_att, max_dir, "Max")

    else:
        print("No global ATTENTION_HISTORY found in transformers module; skipping attention")


def rollout(policy, env, horizon, render=False, video_writer=None, video_skip=5, return_obs=False, camera_names=None):
    """
    Helper function to carry out rollouts. Supports on-screen rendering, off-screen rendering to a video, 
    and returns the rollout trajectory.

    Args:
        policy (instance of RolloutPolicy): policy loaded from a checkpoint
        env (instance of EnvBase): env loaded from a checkpoint or demonstration metadata
        horizon (int): maximum horizon for the rollout
        render (bool): whether to render rollout on-screen
        video_writer (imageio writer): if provided, use to write rollout to video
        video_skip (int): how often to write video frames
        return_obs (bool): if True, return possibly high-dimensional observations along the trajectoryu. 
            They are excluded by default because the low-dimensional simulation states should be a minimal 
            representation of the environment. 
        camera_names (list): determines which camera(s) are used for rendering. Pass more than
            one to output a video with multiple camera views concatenated horizontally.

    Returns:
        stats (dict): some statistics for the rollout - such as return, horizon, and task success
        traj (dict): dictionary that corresponds to the rollout trajectory
    """
    assert isinstance(env, EnvBase) or isinstance(env, EnvWrapper)
    assert isinstance(policy, RolloutPolicy)
    assert not (render and (video_writer is not None))

    policy.start_episode()
    # if not do_once_flag:
    #     print("here:")
    #     print(env)
    #     print(dir(env))
    #     print(env.use_object_obs)
    #     do_once_flag = True

    obs = env.reset()
    state_dict = env.get_state()

    # hack that is necessary for robosuite tasks for deterministic action playback
    obs = env.reset_to(state_dict)

    results = {}
    video_count = 0  # video frame counter
    total_reward = 0.
    traj = dict(actions=[], rewards=[], dones=[], states=[], initial_state_dict=state_dict)
    if return_obs:
        # store observations too
        traj.update(dict(obs=[], next_obs=[]))
    try:
        for step_i in range(horizon):

            # # get action from policy
            # timestamp = int(time.time() * 1000)

            # # compute occlusion map for agentview_image
            # compute_occlusion_map(
            #     policy,
            #     obs,
            #     image_key="agentview_image",
            #     action_dim=4,        # e.g. gripper open/close
            #     patch_size=24,
            #     stride=3,
            #     baseline="mean",
            #     smooth=True,
            #     sigma=1.0,
            #     frame_idx=0,
            #     save_path=f"../cam_images/{timestamp}.png",  # f-string with 3 decimals
            # )

            # timestamp = int(time.time() * 1000)

            # # compute occlusion map for robot0_eye_in_hand_image
            # compute_occlusion_map(
            #     policy,
            #     obs,
            #     image_key="robot0_eye_in_hand_image",
            #     action_dim=4,        # e.g. gripper open/close
            #     patch_size=24,
            #     stride=3,
            #     baseline="mean",
            #     smooth=True,
            #     sigma=1.0,
            #     frame_idx=0,
            #     save_path=f"../cam_images/{timestamp}.png",
            # )

            act = policy(ob=obs)
            # print(obs.keys())
            # print(obs['agentview_image'].shape)
            # print(act.shape)

            # play action
            next_obs, r, done, _ = env.step(act)

            # compute reward
            total_reward += r
            success = env.is_success()["task"]

            # visualization
            if render:
                env.render(mode="human", camera_name=camera_names[0])
            if video_writer is not None:
                if video_count % video_skip == 0:
                    video_img = []
                    for cam_name in camera_names:
                        video_img.append(env.render(mode="rgb_array", height=512, width=512, camera_name=cam_name))
                    video_img = np.concatenate(video_img, axis=1) # concatenate horizontally
                    video_writer.append_data(video_img)
                video_count += 1

            # collect transition
            traj["actions"].append(act)
            traj["rewards"].append(r)
            traj["dones"].append(done)
            traj["states"].append(state_dict["states"])
            if return_obs:
                traj["obs"].append(obs)
                traj["next_obs"].append(next_obs)

            # break if done or if success
            if done or success:
                break

            # update for next iter
            obs = deepcopy(next_obs)
            state_dict = env.get_state()

    except env.rollout_exceptions as e:
        print("WARNING: got rollout exception {}".format(e))

    stats = dict(Return=total_reward, Horizon=(step_i + 1), Success_Rate=float(success))

    if return_obs:
        # convert list of dict to dict of list for obs dictionaries (for convenient writes to hdf5 dataset)
        traj["obs"] = TensorUtils.list_of_flat_dict_to_dict_of_list(traj["obs"])
        traj["next_obs"] = TensorUtils.list_of_flat_dict_to_dict_of_list(traj["next_obs"])

    # list to numpy array
    for k in traj:
        if k == "initial_state_dict":
            continue
        if isinstance(traj[k], dict):
            for kp in traj[k]:
                traj[k][kp] = np.array(traj[k][kp])
        else:
            traj[k] = np.array(traj[k])

    return stats, traj


def run_trained_agent(args):
    # some arg checking
    write_video = (args.video_path is not None)
    assert not (args.render and write_video) # either on-screen or video but not both
    if args.render:
        # on-screen rendering can only support one camera
        assert len(args.camera_names) == 1

    # relative path to agent
    ckpt_path = args.agent

    # device
    device = TorchUtils.get_torch_device(try_to_use_cuda=True)

    # restore policy
    policy, ckpt_dict = FileUtils.policy_from_checkpoint(ckpt_path=ckpt_path, device=device, verbose=True)

    # read rollout settings
    rollout_num_episodes = args.n_rollouts
    rollout_horizon = args.horizon
    if rollout_horizon is None:
        # read horizon from config
        config, _ = FileUtils.config_from_checkpoint(ckpt_dict=ckpt_dict)
        rollout_horizon = config.experiment.rollout.horizon

    # create environment from saved checkpoint
    env, _ = FileUtils.env_from_checkpoint(
        ckpt_dict=ckpt_dict, 
        env_name=args.env, 
        render=args.render, 
        render_offscreen=(args.video_path is not None), 
        verbose=True,
    )

    # maybe set seed
    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    # maybe create video writer
    video_writer = None
    if write_video:
        video_writer = imageio.get_writer(args.video_path, fps=20)

    # maybe open hdf5 to write rollouts
    write_dataset = (args.dataset_path is not None)
    if write_dataset:
        data_writer = h5py.File(args.dataset_path, "w")
        data_grp = data_writer.create_group("data")
        total_samples = 0

    rollout_stats = []
    for i in range(rollout_num_episodes):
        stats, traj = rollout(
            policy=policy, 
            env=env, 
            horizon=rollout_horizon, 
            render=args.render, 
            video_writer=video_writer, 
            video_skip=args.video_skip, 
            return_obs=(write_dataset and args.dataset_obs),
            camera_names=args.camera_names,
        )
        rollout_stats.append(stats)        

        if write_dataset:
            # store transitions
            ep_data_grp = data_grp.create_group("demo_{}".format(i))
            ep_data_grp.create_dataset("actions", data=np.array(traj["actions"]))
            ep_data_grp.create_dataset("states", data=np.array(traj["states"]))
            ep_data_grp.create_dataset("rewards", data=np.array(traj["rewards"]))
            ep_data_grp.create_dataset("dones", data=np.array(traj["dones"]))
            if args.dataset_obs:
                for k in traj["obs"]:
                    ep_data_grp.create_dataset("obs/{}".format(k), data=np.array(traj["obs"][k]))
                    ep_data_grp.create_dataset("next_obs/{}".format(k), data=np.array(traj["next_obs"][k]))

            # episode metadata
            if "model" in traj["initial_state_dict"]:
                ep_data_grp.attrs["model_file"] = traj["initial_state_dict"]["model"] # model xml for this episode
            ep_data_grp.attrs["num_samples"] = traj["actions"].shape[0] # number of transitions in this episode
            total_samples += traj["actions"].shape[0]

    rollout_stats = TensorUtils.list_of_flat_dict_to_dict_of_list(rollout_stats)
    avg_rollout_stats = { k : np.mean(rollout_stats[k]) for k in rollout_stats }
    avg_rollout_stats["Num_Success"] = np.sum(rollout_stats["Success_Rate"])
    print("Average Rollout Stats")
    print(json.dumps(avg_rollout_stats, indent=4))

    visualize_cam()
    visualize_attention()

    if write_video:
        video_writer.close()

    if write_dataset:
        # global metadata
        data_grp.attrs["total"] = total_samples
        data_grp.attrs["env_args"] = json.dumps(env.serialize(), indent=4) # environment info
        data_writer.close()
        print("Wrote dataset trajectories to {}".format(args.dataset_path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # Path to trained model
    parser.add_argument(
        "--agent",
        type=str,
        required=True,
        help="path to saved checkpoint pth file",
    )

    # number of rollouts
    parser.add_argument(
        "--n_rollouts",
        type=int,
        default=27,
        help="number of rollouts",
    )

    # maximum horizon of rollout, to override the one stored in the model checkpoint
    parser.add_argument(
        "--horizon",
        type=int,
        default=None,
        help="(optional) override maximum horizon of rollout from the one in the checkpoint",
    )

    # Env Name (to override the one stored in model checkpoint)
    parser.add_argument(
        "--env",
        type=str,
        default=None,
        help="(optional) override name of env from the one in the checkpoint, and use\
            it for rollouts",
    )

    # Whether to render rollouts to screen
    parser.add_argument(
        "--render",
        action='store_true',
        help="on-screen rendering",
    )

    # Dump a video of the rollouts to the specified path
    parser.add_argument(
        "--video_path",
        type=str,
        default=None,
        help="(optional) render rollouts to this video file path",
    )

    # How often to write video frames during the rollout
    parser.add_argument(
        "--video_skip",
        type=int,
        default=5,
        help="render frames to video every n steps",
    )

    # camera names to render
    parser.add_argument(
        "--camera_names",
        type=str,
        nargs='+',
        default=["agentview"],
        help="(optional) camera name(s) to use for rendering on-screen or to video",
    )

    # If provided, an hdf5 file will be written with the rollout data
    parser.add_argument(
        "--dataset_path",
        type=str,
        default=None,
        help="(optional) if provided, an hdf5 file will be written at this path with the rollout data",
    )

    # If True and @dataset_path is supplied, will write possibly high-dimensional observations to dataset.
    parser.add_argument(
        "--dataset_obs",
        action='store_true',
        help="include possibly high-dimensional observations in output dataset hdf5 file (by default,\
            observations are excluded and only simulator states are saved)",
    )

    # for seeding before starting rollouts
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="(optional) set seed for rollouts",
    )

    args = parser.parse_args()
    run_trained_agent(args)

