# FUTURE.md — maxent_irl_maps

> ROS2 package implementing Maximum-Entropy Inverse Reinforcement Learning (MaxEnt IRL) for off-road terrain costmap and speedmap generation, with CVaR-based risk-sensitive planning support.
> Last updated: 2026-03-05

## Purpose
Converts perception gridmaps (geometric + visual features from DINO/semantic features) into learned costmaps and speedmaps for off-road robot navigation. An ensemble of IRL-learned neural networks produces cost distributions per cell; CVaR (Conditional Value at Risk) aggregates the ensemble into a single risk-sensitive costmap. The speedmap provides velocity recommendations per terrain cell. Part of the autonomy/navigation subsystem.

## Nodes

| Node Name | File | Purpose |
|-----------|------|---------|
| `cvar_maxent_irl` (executable) | `maxent_irl_maps/gridmap_to_cvar_costmap_node.py` | Subscribes to perception GridMap, runs ensemble IRL network, publishes CVaR costmap + speedmap GridMap |

## Design Pattern

**Reactive event-driven + risk aggregation:**
- `handle_grid_map`: Main callback — extracts feature tensors from `GridMap`, normalizes with dataset statistics, runs `network.ensemble_forward()`, computes CVaR costmap and speed quantile speedmap, publishes output `GridMap`
- `handle_cvar`: Updates the CVaR risk parameter (range: -1.0 to 1.0). Higher CVaR = more risk-averse (uses worst-case ensemble members).
- `handle_lcb`: Updates the speed quantile `q` (range: 0.0 to 1.0). Lower q = more conservative speed.
- Elevation features (`min_elevation`, `mean_elevation`, `max_elevation`, `terrain`) are height-adjusted relative to current robot altitude from odometry.

**Ensemble inference:**
```python
res = self.network.ensemble_forward(map_feats_norm)
costmaps = res["costmap"]   # shape: [ensemble_size, H, W]
speedmap_probs = res["speedmap"]  # categorical distribution over speed bins

cvar_costmap = compute_map_cvar(costmaps, cvar)  # CVaR over ensemble
speedmap = compute_speedmap_quantile(speedmap_cdf, speed_bins, q)
```

**Categorical speedmap:** Speed is represented as a probability distribution over discrete speed bins. The q-quantile of the per-cell CDF gives the "safe speed" at quantile q.

**Baseline modes:** Set `baseline` param to `alter`, `semantic`, or `alter_semantic` to run non-IRL heuristic baselines instead of the learned network.

## ROS Interfaces

### Subscribers
| Topic | Type | Notes |
|-------|------|-------|
| `gridmap_topic` (default: `/dino_gridmap`) | `grid_map_msgs/GridMap` | Input perception map with feature layers |
| `odom_topic` (default: `/superodometry/integrated_to_init`) | `nav_msgs/Odometry` | Robot height for elevation normalization |
| `cvar_topic` (default: `/irl_cvar`) | `std_msgs/Float32` | CVaR risk parameter (-1, 1); controls risk aversion |
| `speedmap_q_topic` (default: `/speedmap_quantile`) | `std_msgs/Float32` | Speed quantile (0, 1); controls speed conservatism |

### Publishers
| Topic | Type | Notes |
|-------|------|-------|
| `output_topic` (default: `/local_navmap`) | `grid_map_msgs/GridMap` | Output with `costmap` and `speedmap` layers |

### Parameters

| Param | Source | Default | Description |
|-------|--------|---------|-------------|
| `device` | YAML | `cuda` | PyTorch device (`cuda` or `cpu`) |
| `models_dir` | launch arg | `''` | Base directory for model files |
| `model_fp` | launch arg | `''` | Relative path to model file (appended to `models_dir`) |
| `baseline` | YAML | `none` | Baseline mode: `alter`, `semantic`, `alter_semantic`, or `none` |
| `gridmap_topic` | YAML | `/dino_gridmap` | Input GridMap topic |
| `output_topic` | YAML | `/local_navmap` | Output GridMap topic |
| `odom_topic` | YAML | `/superodometry/integrated_to_init` | Odometry topic |
| `cvar_topic` | YAML | `/irl_cvar` | CVaR input topic |
| `speedmap_q_topic` | YAML | `/speedmap_quantile` | Speed quantile input topic |

## Launch Files

```bash
ros2 launch maxent_irl_maps cvar_maxent_irl.launch.py \
  model_fp:=my_model.pt \
  models_dir:=/path/to/models
```

Parameters loaded from `config/ros/default_params.yaml` (installed to package share).

## Config Files

**`config/ros/default_params.yaml`**: ROS node parameters (topics, device). Loaded by launch file.

**`config/training/`**: Neural network training configurations (learning rate, network architecture, feature sets). Used by training scripts, not at inference time.

**`config/mpc/`**: MPPI planner configs used in evaluation scripts (not ROS runtime).

**`config/preproc/`**: Preprocessing configs for dataset feature extraction.

**`config/map_bounds/`**: Geographic boundaries for specific test sites (e.g., `gascola.yaml`).

## Key Dependencies

| Dependency | Usage |
|------------|-------|
| `torch` / CUDA | Neural network ensemble inference |
| `grid_map_msgs` | Input/output GridMap ROS messages |
| `ros_torch_converter` | `GridMapToTorchMap` — converts GridMap layers to torch tensors |
| `maxent_irl_maps.utils` | `compute_map_cvar()`, `compute_speedmap_quantile()` |
| `maxent_irl_maps.experiment_management` | `load_net_for_eval()` — loads trained IRL model checkpoint |

## Build Notes

Hybrid package: `ament_cmake` + `ament_python`. The Python entry points are registered via `setup.py`:
```bash
colcon build --packages-select maxent_irl_maps
```

Training scripts in `scripts/` are standalone Python files, not ROS nodes. Run directly:
```bash
python3 scripts/run_experiment.py --config config/training/default.yaml
```

Model training requires expert demonstration data (bagfiles or preprocessed dataset). See `maxent_irl_maps/dataset/maxent_irl_dataset.py`.

## Known Issues

| Severity | Description |
|----------|-------------|
| High | If `model_fp` is empty or incorrect, `load_net_for_eval()` will crash on startup — no graceful fallback |
| Medium | Feature normalization uses dataset statistics stored in the IRL checkpoint (`feature_mean`, `feature_std`) — mismatch between training data and runtime features will produce silent incorrect costs |
| Medium | `handle_grid_map` runs blocking GPU inference on the ROS callback thread — could cause topic queue backup at high gridmap rates |
| Low | CVaR bounds check uses exclusive comparison (`> -1.0 and < 1.0`) — exact values -1.0 and 1.0 are rejected |
| Low | `create_ego_features()` always initializes speed feature as zeros regardless of `self.current_speed` (multiplication by zero bug: `torch.zeros(...) * self.current_speed == 0`) |
| Info | Maintained by striest@andrew.cmu.edu; research code — training pipeline is separate from ROS node |
