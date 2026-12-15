# YuNet face detection at three resolutions

How much speed do you trade for more detections? This project runs OpenCV’s YuNet detector on the same 732-frame video at three input sizes. It includes a live webcam demo and a benchmark you can run without a camera.

![Sample frame from the video with YuNet face boxes](images/demo_frame.png)

## Benchmark

On an **Apple M4 with OpenCV 5.1.0**, increasing the input width from 320 to 640 pixels raised the number of frames with detections from 223 to 273. Throughput fell from 155 to 59 frames per second.

| Input | Frames per second | Frames with a detection | Mean boxes per frame |
| --- | ---: | ---: | ---: |
| 160 × 160 | 236.42 | 74 / 732 | 0.126 |
| 320 × 320 | 154.55 | 223 / 732 | 0.504 |
| 640 × 640 | 59.26 | 273 / 732 | 0.596 |

[Hardware and measurements](reports/hardware_rerun.json) · [Initial run](reports/benchmark.json) · [Notebook](notebooks/01-benchmark.ipynb)

Each run includes video decoding and detection. The [detector](src/detectors.py) resizes the full frame to a square, filters at a confidence threshold of 0.6 and scales boxes back to the original dimensions. The clip has no ground-truth labels. Boxes may include false positives or the same person across frames. Estimating precision and recall would require labeled frames.

The initial run used an unrecorded hardware configuration. Its [plot](images/tradeoff.png) and timings belong to that run alone. Other workloads can change throughput.

## Run locally

The [ONNX model](models/face_detection_yunet_2023mar.onnx) and [sample video](assets/face-walking.mp4) are included. From the repository root with Python 3.12, run the following commands.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python src/benchmark.py --save-sample-frame
```

The [benchmark](src/benchmark.py) updates `reports/benchmark.json` and writes annotated frames to `images/`. Add `--max-frames 100` for a short run or `--video path/to/clip.mp4` for a different clip.

For a live preview, run `python scripts/webcam_detect.py --size 320`. Press **Q** or **Esc** to quit.

## Sources

[YuNet from OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) · [Intel sample videos](https://github.com/intel-iot-devkit/sample-videos)
