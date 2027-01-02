<div align="center">

# Kairo

**See what the computer sees when it looks at your hands. Then make it answer.**

A computer vision project in Python and OpenCV, with a live view that peels the picture apart layer by layer.

![Kairo reading a hand, joint by joint](docs/shots/start.webp)

</div>

## One hand, five ways of seeing it

| Layer | What it shows | How |
|---|---|---|
| **Shape** | The outline, the hull and the gaps between fingers | Colour model learned live, contours, convexity defects |
| **Motion** | Which way everything is moving | Dense optical flow (Farneback) |
| **Joints** | 21 points and the angle at each finger | Two neural networks run by OpenCV's `dnn` module |
| **Reasons** | The gesture, how sure it is, and why | Readable rules, or the examples it was taught |
| **Effects** | Fire, ice, water and vines that follow the hand | Fluid simulation in WebGL 2 |

Each layer can be switched on and off while it runs.

![The joints layer with finger angles and the decision panel](docs/shots/layers.webp)

## Teach it your own gesture

Name a gesture, hold it up, and Kairo records 45 examples in a few seconds. It recognises the gesture straight away, and can say "not sure" when nothing matches. New gestures can be tied to any effect.

**Test me** checks it honestly: one whole recording is hidden, and the others have to recognise it. Frames from a single recording look almost alike, so splitting by frame would flatter the score.

## Classic vision against a neural network

The same hand is read twice, side by side: once by colour and outline, once by joints. Kairo shows how often they agree and what each costs in milliseconds.

Fixed skin-colour ranges fail on many skin tones and lamps. Kairo learns the colours of the palm **and** the colours around the hand, then keeps the pixels that fit the first better than the second. On a test clip where skin and background were nearly the same shade, agreement with the joints rose from 30% to 69%.

## How it fits together

```
webcam ─► browser ─► small frames ─► Python and OpenCV
             ▲                         hands.py     find palms, place joints, follow them
             │                         shape.py     colour, outline, fingers
             │                         motion.py    optical flow
             └──── what it saw ◄────── gestures.py  decide, learn, test itself
```

The webcam picture never waits for the analysis, so the video stays smooth. Everything runs on one computer, and the server only accepts connections from it.

![A water ribbon following the hand](docs/shots/water.webp)

## Run it

On Windows, double-click `start.bat`. Anywhere else, with Python 3.10 or newer:

```
pip install -r requirements.txt
python -m kairo            # live view in the browser
python -m kairo --window   # the same eyes in a plain OpenCV window
python -m pytest           # tests
```

`index.html` also opens by itself and reads hands in the browser, without Shape, Motion and teaching.

## Known limits

- OpenCV 5 does not yet return every output of these two networks, so Kairo uses OpenCV 4.
- Touching or blurred fingers fool the outline reader. The joints usually survive.
- Accuracy has been checked on short clips, not yet on many people or lighting conditions.

The two networks come from Google's MediaPipe under the Apache License 2.0. See [models/NOTICE.md](models/NOTICE.md). The earlier game version lives on under the tag `game-v1`.

Some effects flash brightly. Reduced-motion settings turn the flashes off.
