# RGB and IR tracking handoff

The nine annotated videos show the eight-class YOLO26s detector with the same tracker applied to full held-out clips. Start with `videos/rgb/drone_continuous.mp4`, `videos/ir/drone_reentry.mp4`, and the bird and airplane clips in both folders.

## What the results show

| Clip | RGB matched boxes | IR matched boxes |
| --- | ---: | ---: |
| Shared easy drone sequence | 138 / 139 | 137 / 139 |
| Shared harder drone sequence | 684 / 862 | 711 / 850 |
| Bird | 284 / 305 | 299 / 300 |
| Airplane | 296 / 301 | 299 / 300 |

A match requires the correct class and at least 0.50 IoU. The shared hard drone sequence had 47 visible-frame ID switches in RGB and 46 in IR. The drone was labeled visible for different numbers of frames in the two modalities. Bird and airplane recordings differ between RGB and IR. Neither model produced a confirmed drone track in its bird or airplane clip. See `figures/drone_reentry_timeline.png` and the per-frame metrics for details.

Orange and blue boxes show the model’s confirmed tracks. The numbers are temporary track IDs. Thin green boxes on the drone clips mark the dataset annotations.

## Run on a new clip

Use Python 3.10 or later with Ultralytics, OpenCV, and NumPy installed. Use a fresh output directory and an original input clip, since the demo videos already have boxes burned in.

```bash
python track_video.py --weights checkpoints/thermal_eight_class_best.pt \
  --video /path/to/original_thermal_clip.mp4 --output thermal_demo --device cpu
```

For RGB, select `checkpoints/rgb_eight_class_best.pt` and an RGB input clip. Use `--annotations` with Anti-UAV JSON to score a drone clip. The bird and airplane scorer requires the Svanström files and the existing project annotation decoder. The videos and scores were produced on a Mac. Raspberry Pi 5 speed and RAM still need to be measured. A Raspberry Pi Pico cannot run these checkpoints directly.

## Data and model sources

This handoff records the team's earlier eight-class RGB and IR detection experiment. The `main` branch documents the UAV-CB experiment.

- Drone tracking clips and annotations: [Anti-UAV](https://github.com/ZhaoJ9014/Anti-UAV).
- Bird and airplane tracking clips: Svanström, Alonso-Fernandez, and Englund, [A Dataset for Multi-Sensor Drone Detection](https://github.com/DroneDetectionThesis/Drone-detection-dataset).
- The checkpoints use Ultralytics YOLO26s and were fine-tuned with [DroneVehicle](https://github.com/VisDrone/DroneVehicle), Anti-UAV, and Svanström data.
