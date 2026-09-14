# Cross-Spectral Stereo Inertial Odometry
This repository contains the implementation of **Cross-Spectral Stereo Inertial Odometry** (IEEE RA-L, 2026).

The system estimates the motion of a sensor rig with an **RGB camera, a thermal camera, and an IMU**. It treats the RGB and thermal cameras as one cross-spectral stereo pair. The rig is also called "odd-eye", and the ROS packages use that name.

- The odometry backend is built on **DM-VIO** (delayed-marginalization visual-inertial odometry), which in turn builds on **DSO** (Direct Sparse Odometry).

- RGB–thermal correspondences come from a learned cross-spectral matcher built on **MINIMA**. It runs as a separate ROS service. The odometry node sends it one rectified RGB/thermal pair per keyframe and turns the returned matches into stereo depth seeds.

- If the thermal camera stops sending frames for a while (for example, during non-uniformity correction, NUC), the node detects the gap and keeps running on the RGB stream alone.

## Table of Contents
- [Paper and Citation](#paper-and-citation)

- [Acknowledgements](#acknowledgements)

- [Requirements](#requirements)

- [Build](#build)

- [Matcher Weights](#matcher-weights)

- [Dataset](#dataset)

- [Running](#running)

- [License and Third-Party Notice](#license-and-third-party-notice)

## Paper and Citation
**Cross-Spectral Stereo Inertial Odometry**

Seungsang Yun, Hyunsoo Jang, Tai Hyoung Rhee, Hyunho Song, Hyeonjae Gil, Ayoung Kim

*IEEE Robotics and Automation Letters*, vol. 11, no. 9, pp. 10417–10424, 2026.

DOI: [10.1109/LRA.2026.3711429](https://doi.org/10.1109/LRA.2026.3711429)

If you use this work, please cite:

```bibtex
@ARTICLE{syun26xstereovio,
author={Yun, Seungsang and Jang, Hyunsoo and Rhee, Tai Hyoung and Song, Hyunho and Gil, Hyeonjae and Kim, Ayoung},
journal={IEEE Robotics and Automation Letters},
title={Cross-Spectral Stereo Inertial Odometry},
year={2026},
volume={11},
number={9},
pages={10417-10424},
doi={10.1109/LRA.2026.3711429}}
```

This project builds on DM-VIO and DSO. Please also cite them:

```bibtex
@article{stumberg22dmvio,
author = {L. von Stumberg and D. Cremers},
title = {{DM-VIO}: Delayed Marginalization Visual-Inertial Odometry},
journal = {{IEEE} Robotics and Automation Letters ({RA-L})},
year = {2022},
volume = {7},
number = {2},
pages = {1408-1415},
doi = {10.1109/LRA.2021.3140129}
}

@article{engel2018dso,
author = {J. Engel and V. Koltun and D. Cremers},
title = {Direct Sparse Odometry},
journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence},
year = {2018},
volume = {40},
number = {3},
pages = {611-625},
doi = {10.1109/TPAMI.2017.2658577}
}
```

If you use the cross-spectral matcher (`oddeye_matcher`), please also cite MINIMA and RoMa:

```bibtex
@inproceedings{ren2025minima,
title={MINIMA: Modality Invariant Image Matching},
author={Ren, Jiangwei and Jiang, Xingyu and Li, Zizhuo and Liang, Dingkang and Zhou, Xin and Bai, Xiang},
booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
year={2025}
}

@inproceedings{edstedt2024roma,
title={{RoMa: Robust Dense Feature Matching}},
author={Edstedt, Johan and Sun, Qiyu and Bökman, Georg and Wadenbäck, Mårten and Felsberg, Michael},
booktitle={IEEE Conference on Computer Vision and Pattern Recognition},
year={2024}
}
```

## Acknowledgements
This project builds on the following works:

- **DM-VIO** by Lukas von Stumberg and Daniel Cremers. Most of the IMU integration, IMU initialization, GTSAM integration, and delayed marginalization code, along with the ROS wrapper structure, comes from DM-VIO.

- **DSO** by Jakob Engel, Vladlen Koltun, and Daniel Cremers. DM-VIO builds on DSO for its direct visual frontend and optimization backend. This repository extends that code for the cross-spectral stereo setup.

- **MINIMA** by Jiangwei Ren et al. The cross-spectral matcher uses a TorchScript-traced RoMa-based model built on MINIMA.

We thank the authors for making their work available.

## Requirements
### Reference environment
The code was developed and tested with:

| Component | Version |
|-----------|---------|
| OS        | Ubuntu 22.04 |
| ROS       | ROS 1 Noetic |
| Compiler  | GCC 11.4 (C++17) |
| CMake     | 3.22 |
| GTSAM     | 4.2.0 |
| Pangolin  | 0.6 |
| OpenCV    | 4.5.4 |
| Eigen     | 3.4.0 |
| yaml-cpp  | 0.7.0 |
| Python    | 3.10 |
| PyTorch   | 2.x with CUDA |
| GPU       | NVIDIA GPU with CUDA (for the matcher) |

Other versions may also work, but we have not tested them.

### C++ dependencies
Required by `dmvio` and `oddeye_ros` (see their `CMakeLists.txt`):

- ROS Noetic packages: `roscpp`, `rospy`, `sensor_msgs`, `geometry_msgs`, `std_msgs`, `cv_bridge`, `message_generation`, `message_runtime`, `message_filters`, `rosbag`

- Eigen3, SuiteSparse (CHOLMOD / CXSparse), Boost (`system`, `thread`, `filesystem`, `chrono`, `serialization`, `date_time`, `timer`, `regex`), yaml-cpp, OpenCV

- **GTSAM** (tested with 4.2.0)

- **Pangolin** (tested with 0.6). `oddeye_ros` requires it, and it provides the GUI.

- Optional: OpenMP (parallel per-point weight computation), libzip

On Ubuntu, most system libraries can be installed with:

```bash
sudo apt install cmake libsuitesparse-dev libeigen3-dev libboost-all-dev libyaml-cpp-dev libopencv-dev libzip-dev
```

GTSAM and Pangolin are usually built from source. We built GTSAM with the following options (as recommended by DM-VIO):

```bash
cmake -DGTSAM_POSE3_EXPMAP=ON -DGTSAM_ROT3_EXPMAP=ON -DGTSAM_USE_SYSTEM_EIGEN=ON -DGTSAM_BUILD_WITH_MARCH_NATIVE=OFF ..
```

### Python dependencies
- **Build time:** `empy` (`import em`) for the Python interpreter that `catkin_make` uses. `gencpp` needs it to generate the `dmvio` service headers.

- **Matcher runtime** (`oddeye_matcher`):

- `torch` (CUDA build recommended; without CUDA the matcher falls back to the CPU, which is much slower)

- `numpy`, `opencv-python` (`cv2`)

- ROS Python packages: `rospy`, `cv_bridge`, `rosgraph`, `rosservice`, `roslaunch`

> **Note:** If `cv_bridge` was built against NumPy 1.x (the usual case for ROS Noetic), install `numpy<2` in the matcher's Python environment. Otherwise importing `cv_bridge` fails with `_ARRAY_API not found`.

## Build
The repository root is the catkin workspace, so build from there.

```bash
cd <path-to-this-repository>
source /opt/ros/noetic/setup.bash      # or the setup.bash of your ROS Noetic installation

./export.sh
```

`export.sh` builds all three packages (`dmvio`, `oddeye_matcher`, `oddeye_ros`) in one pass. It runs this command:

```bash
catkin_make -j8 -DPYTHON_EXECUTABLE=/usr/bin/python3
```

- Set `PYTHON_EXECUTABLE` if your system Python 3 with `empy` is somewhere else, e.g. `PYTHON_EXECUTABLE=/path/to/python3 ./export.sh`.

- Any extra arguments are forwarded to `catkin_make`, e.g. `./export.sh -DCMAKE_BUILD_TYPE=Release`.

- The default build type is `RelWithDebInfo`.

- If `src/CMakeLists.txt` does not exist, `catkin_make` creates it (a symlink to catkin's `toplevel.cmake`).

After the build, source the workspace in every terminal you use:

```bash
source devel/setup.bash
```

## Matcher Weights
Download the matcher weights (`roma_traced_448_672.pt`) from:

**https://1drv.ms/f/c/64d806e11433d096/IgBLPYhRrxp2RIhtTheMndLFAdDRc8JU8WkTYwj97u7r4AE?e=36iLKf**

Place the file in `src/oddeye_matcher/weights/`:

```text
src/oddeye_matcher/weights/roma_traced_448_672.pt
```

## Dataset
Download the dataset from:

**https://1drv.ms/f/c/64d806e11433d096/IgChW5-XAqEHTJYdSt-h0Nd0AXMEC93Qt1u6hk3LNaK42QI?e=b9LX01**

The sequences are ROS 1 bag files. You can store them anywhere; the examples below use `<dataset_dir>/<sequence>.bag`.

Each bag contains the following topics (check with `rosbag info <sequence>.bag`):

| Topic | Type | Notes |
|-------|------|-------|
| `/imu` | `sensor_msgs/Imu` | IMU |
| `/left/image_color` | `sensor_msgs/Image` | RGB, `bgr8`, 640×512 |
| `/right/image_color` | `sensor_msgs/Image` | RGB, `bgr8`, 640×512 |
| `/thermal_14bit_left/image_raw` | `sensor_msgs/Image` | Thermal, `mono16`, 640×512 |
| `/thermal_14bit_right/image_raw` | `sensor_msgs/Image` | Thermal, `mono16`, 640×512 |
| `/ouster/points` | `sensor_msgs/PointCloud2` | LiDAR (not used by the odometry) |

The default configuration in `config/` uses **`/left/image_color` (RGB, `cam_0`)** and **`/thermal_14bit_right/image_raw` (thermal, `cam_1`)** together with `/imu`. The calibration files in `config/` belong to this sensor pair.

## Running
```bash
# Terminal 1: matcher + odometry node
source devel/setup.bash
roslaunch oddeye_ros oddeye.launch

# Terminal 2: once the log shows "[wait_for_matcher] matcher is serving ...", play a sequence
source devel/setup.bash
rosbag play <dataset_dir>/<sequence>.bag
```

`oddeye.launch` starts the matcher and holds the odometry node back until the matcher has finished warming up. If a matcher is already running, it is reused. Play bags at normal speed, because thermal NUC detection is based on when messages arrive. Stop with `Ctrl+C` when the bag ends; the node then writes `result.txt`.

## License and Third-Party Notice
See the `LICENSE` file in each package (`src/dm-vio`, `src/oddeye_ros`, `src/oddeye_matcher`).

This project builds upon and uses third-party software including DM-VIO, DSO, and MINIMA, as well as other components such as RoMa. These projects and their dependencies may be distributed under their own licenses. Users are responsible for reviewing and complying with the licenses of the corresponding upstream projects and third-party components.