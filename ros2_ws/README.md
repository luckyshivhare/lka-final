# aBAJA 2027 – Lane Keeping Assist (LKA), ROS 2 workspace

ROS 2 Humble (Python, topics only) workspace that uses the **LKA-OD lane model of this repository
unchanged** (read-only) and turns its lane mask into the two numbers a steering controller needs:

* **CTE** – cross-track error: how far the car is from the lane centre (m, > 0 = car RIGHT of centre)
* **HE** – heading error: angle between the lane direction and the car (rad, > 0 = lane turns LEFT)

Tested in IPG CarMaker 15 (simulation) against ground truth, and on real road videos.

## Folder structure

    ros2_ws/
    ├── src/
    │   ├── a_msgs/         messages: LaneDetection, VehicleControl, VehicleStatus, ...
    │   ├── a_perception/   lane_detection_node + lane_lines.py (step 2) + lane_geometry.py (steps 3-5)
    │   ├── a_hardware/     carmaker_bridge_node (CarMaker camera -> ROS 2); other nodes are placeholders
    │   ├── a_bringup/      launch files (sim_lane.launch.py)
    │   └── a_control, a_localization, a_planning   empty placeholders (controller comes next)
    ├── tools/              test and check tools (no ROS package, run with python3)
    └── docs/               reports, workflow and verification PDFs

## Pipeline (one camera frame)

| Step | Where | What |
|---|---|---|
| 0 | carmaker_bridge_node / tools/video_source.py | camera -> `/camera/camera_frame_raw` (rgb8, 640x640) |
| 1 | lane_detection_node | RGB->BGR, LKA-OD model -> mask (0 road, 1 solid, 2 dashed) |
| 2 | lane_lines.py | each painted line -> centre-line of pixel points |
| 3 | lane_geometry.py | own lane: nearest line left + right of the car |
| 4 | lane_geometry.py | pixels -> road metres (camera model), fit Y = c0 + c1 X + c2 X^2 (0-15 m) |
| 5 | lane_geometry.py | checks (both lines, width), centre line, CTE, HE |
| 6 | tools/lane_filter.py | Kalman filter with car speed + yaw rate (removes curve saw-tooth) |

Output topics: `/perception/lane_detection` (a_msgs/LaneDetection), `/perception/lane_mask`,
`/perception/lane_overlay`, and `/perception/lane_filtered` (from lane_filter).

## Requirements

* Ubuntu 22.04, ROS 2 Humble
* This repository (LKA-OD) with the model weights `runs/multi/bdd_laptop/weights/best.pt`
  and its own Python requirements (see the main README of this repository)
* `pip install opencv-python numpy scipy` (if not already there)
* Only for CarMaker / ground-truth tools: IPG CarMaker 15 and `pip install pycarmaker`

## Build

    cd <path>/LKA-OD/ros2_ws
    colcon build
    source install/setup.bash
    export LKA_OD_PATH=<path>/LKA-OD        # where the model repository is (default: ~/LKA-OD)

## Run

**A. Real camera (USB webcam, e.g. Logitech C922) or a video file** – 3 terminals, each after `source install/setup.bash`:

    python3 tools/video_source.py 0                       # webcam /dev/video0  (or: a video file path)
    ros2 run a_perception lane_detection_node --ros-args \
        -p cam_fov_deg:=70.4 -p cam_pitch_deg:=<pitch> -p cam_height_m:=<height> -p lane_width_m:=0.0
    python3 tools/lka_viewer.py 70.4 <pitch> <height> 0   # 8-panel step-by-step window

* `cam_fov_deg`: horizontal field of view of the camera (C922 at 16:9 about 70 deg; better: calibrate).
* `cam_pitch_deg`: how much the camera looks down (deg), `cam_height_m`: camera height above the road.
* `lane_width_m:=0.0` switches off the lane-width check (use the real lane width when it is known).
* Without the real mount values the **lines and the centre line are correct, but CTE/HE in metres are only
  approximate**. For real numbers: camera calibration (checkerboard) + measured mount.

**B. IPG CarMaker 15** (camera sensor 640x640, FoV 70.42, pitch 7.5, height 1.30 are the node defaults):

    ros2 run a_hardware carmaker_bridge_node --ros-args -p gamma:=4.0
    ros2 run a_perception lane_detection_node
    python3 tools/lka_viewer.py
    python3 tools/lane_filter.py                          # filtered output, needs CarMaker (speed, yaw rate)
    python3 tools/gt_live.py /perception/lane_filtered    # live: ground truth vs our output

## Tools

| File | What it does |
|---|---|
| `tools/video_source.py` | video file or USB webcam as the camera |
| `tools/lka_viewer.py` | 8 panels: camera, mask, line points, left/right, polyfit, centre, CTE+HE, values |
| `tools/lane_filter.py` | Kalman filter (CTE, HE, curvature) with speed and yaw rate |
| `tools/lka_logger.py` | records our output + CarMaker data + every mask (same timestamps) |
| `tools/gt_truth.py` | ground truth CTE/HE from CarMaker pose + exact road geometry (test road `labhansh.rd5`) |
| `tools/gt_live.py` | live window: ground truth vs our output, error statistics |
| `tools/gt_report.py` | offline report (table + graph) for one logger run |
| `tools/cm_probe.py` | asks CarMaker which quantities exist (read-only) |

CarMaker address in the tools: `172.20.48.1:16660` (Windows host seen from WSL) – change it for another setup.
`gt_truth.py` is made for the test road `labhansh.rd5` only.

## Results in CarMaker (vs ground truth, 15 Dec 2026, filtered output)

| | straight road | curve R 68 m |
|---|---|---|
| CTE error RMS | 0.069 m | 0.076 m |
| HE error RMS | 0.14 deg | 0.97 deg |

Short spikes remain at speed bumps and at the start of the curve (CTE max 0.24 m, HE max 2.3 deg).

## Notes

* The LKA-OD model and everything outside `ros2_ws/` is **not changed** by this work.
* Signs: X forward, Y left; CTE > 0 = car right of lane centre; HE > 0 = lane turns left.
* Not yet done: controller (Stanley, steering only), front-axle CTE, real-car calibration.
