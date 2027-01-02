The two networks in this folder are from Google's MediaPipe project, unchanged, under the
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).

- `palm_detection_full.tflite` finds palms in a frame.
- `hand_landmark_full.tflite` places 21 joints on one hand.

Kairo runs them with OpenCV's `dnn` module. Cropping, decoding, tracking and everything after
the joints is Kairo's own code.
