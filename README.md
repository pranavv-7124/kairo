<div align="center">

# KAIRO

### Hold out an open hand. This time, something happens.

Real-time hand understanding with **Python and OpenCV**. One ordinary webcam, no gloves, no sensors.

![A sun held in an open palm, then thrown across the room with a flick](docs/media/throw.webp)

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![JAX](https://img.shields.io/badge/Trained_with-JAX-ff5a2a?style=for-the-badge)
![WebGL 2](https://img.shields.io/badge/WebGL-2-990000?style=for-the-badge&logo=webgl&logoColor=white)

<details>
<summary><b>▶ Watch the full 26-second demo</b> (brief bright flashes)</summary>
<br>
<img src="docs/media/demo.webp" alt="The full demo: holding and throwing a sun, fire, ice, water, two hands, and what the computer sees" width="640">
<br>
<a href="https://github.com/pranavv-7124/kairo/raw/main/docs/media/kairo-demo.mp4">Download it with sound</a>
</details>

**21** joints on each hand &nbsp;·&nbsp; **7** poses &nbsp;·&nbsp; **11** moving gestures &nbsp;·&nbsp; **and it learns yours**

[Powers](#every-gesture-does-something-different) · [What it sees](#one-hand-six-ways-of-seeing-it) · [Movement](#it-understands-movement) · [Results](#steadier-and-harder-to-lose) · [How it works](#how-it-fits-together) · [Run it](#run-it)

</div>

---

The powers are fictional. The computer vision is real. Every moving clip on this page is a screen recording of Kairo running live on an ordinary webcam.

## Every gesture does something different

<table>
<tr>
<td width="50%"><img src="docs/media/fire.webp" alt="Two closed fists with fire rising around them" width="100%"><br><b>Two fists.</b> The furnace opens.</td>
<td width="50%"><img src="docs/media/ice.webp" alt="An open hand with ice spreading over the picture" width="100%"><br><b>Open hand.</b> Ice creeps over the glass and grows from the fingertips.</td>
</tr>
<tr>
<td><img src="docs/media/water.webp" alt="A globe of water resting in an open palm" width="100%"><br><b>Open hand, water.</b> A globe fills the palm.</td>
<td><img src="docs/media/wave.webp" alt="A wave rising across the picture" width="100%"><br><b>Index and little finger.</b> The tide comes in.</td>
</tr>
<tr>
<td><img src="docs/media/two-hands.webp" alt="Two pinching hands with a burning sphere between them" width="100%"><br><b>Two hands, pinching.</b> Something forms between them.</td>
<td><img src="docs/media/throw-right.webp" alt="A sun leaving an open hand to the right" width="100%"><br><b>A flick.</b> The sun goes where the hand was going.</td>
</tr>
</table>

## Hold it, throw it, catch it

A sun, a water globe or a black hole is a thing of its own. It rests in the open palm and stays there while the hand moves, even when a blurred frame hides the pose for a moment. Flick the hand and it flies the way the hand was going at its fastest. Put the other open hand in its way to catch it.

The picture on screen is always newer than the last hand reading, so Kairo measures that delay and places the object where the hand should be by now. In a simulation at 20 readings a second, that cut the gap between palm and object by about 80% in slow movement and by half in quick movement.

<table>
<tr>
<td width="50%"><img src="docs/media/impact.webp" alt="A black and white impact frame with lightning" width="100%"></td>
<td width="50%"><img src="docs/media/between.webp" alt="Two open hands facing each other among sparks and fire" width="100%"></td>
</tr>
</table>

## One hand, six ways of seeing it

![A fist with its joints, finger angles and outline drawn on it](docs/media/sees.webp)

| Layer | What it shows | How |
|---|---|---|
| **Shape** | The outline, the hull and the gaps between fingers | Colour model learned live, contours, convexity defects |
| **Motion** | Which way everything is moving | Dense optical flow (Farneback) |
| **Joints** | 21 points and the angle at each finger | Two neural networks run by OpenCV's `dnn` module |
| **Reasons** | The gesture, how sure it is, and why | Readable rules, or the examples it was taught |
| **Trail** | The path of the hand, and the move it made | A small network trained for this project |
| **Effects** | Fire, ice, water and vines that follow the hand | Fluid simulation in WebGL 2 |

Each layer can be switched on and off while it runs.

![The joints layer with finger angles and the decision panel](docs/shots/layers.webp)

## It understands movement

![A swipe to the right, with the trail of the hand](docs/shots/moves.webp)

Eleven moving gestures: **swipe** left, right, up and down, **clockwise** and **anticlockwise** circles, **wave**, **push**, **pull**, **grab** and **release**. Any of them can be tied to an effect.

The last 1.6 seconds of a hand become a small table that does not depend on where the hand is, how big it looks or how fast the camera runs. A network of about 50,000 numbers reads it in around a millisecond, with plain numpy in Python and plain JavaScript in the page.

It learned from 2.7 million examples. The hand shapes are real. The movement is generated, along with everything that goes wrong in real life: uneven frame rates, shake, lost frames, hands that drift, fidget, or come back after a swipe.

| Exam | Result |
|---|---|
| Generated streams with hand shapes it never saw | 94.7% of 2,420 moves right, 1.8% mixed up |
| A photographed hand, moved by computer with blur, noise and dim light, through the whole pipeline | 106 of 108 right, and silent in 24 of 24 clips without a move |
| Real recorded fingertips drawing circles | 90 to 95% anticlockwise, 71 to 86% clockwise, never the wrong way round |

A hand that is only passing by is not giving an order. Across 80 clips of hands trembling, swaying, and entering or leaving the picture, Kairo named a move by mistake 3 times.

**Test my moves** lets anyone repeat the exam on themselves: Kairo asks for each gesture twice, mixes in moments of holding still, and shows what it got right, missed or misread.

![The self-test with a score for every move, done here with a model hand](docs/shots/test.webp)

Swipes, waves, pushes and grabs have not yet been measured on recordings of real people. That is the next step.

## Look again, slowly

**Replay** keeps the last five seconds. Step through them frame by frame to see the joints, the gesture and the moment a move was recognised.

## Steadier, and harder to lose

| | Before | Now |
|---|---|---|
| At least one hand followed, normal light | 89% | 96% |
| Both hands followed, normal light | 54% | 83% |
| At least one hand followed, dim light | 61% | 90% |
| Both hands followed, blurred by fast movement | 14% | 73% |
| Pointing read correctly, real hands | 79% | 83% |
| OK sign read correctly, real hands | 61% | 100% |
| Shake left in a resting hand, simulated | all of it | about a third |

Tracking was measured on one 70-frame clip, poses on 4,787 recorded hands. The finger reader is scored only on stretches of recording it did not learn from.

Kairo also estimates how far away the hand is. `solvePnP` on the network's 3-D hand was tried first, and a simple comparison with known palm proportions turned out three times steadier, so the simple one stayed.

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
             │                         moves.py     swipes, circles, waves
             │                         steady.py    calm joints without lag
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

To train the networks again: `pip install jax`, then `python -m train.fingers`, `python -m train.moves`, `python -m train.exam` and `python -m train.export`.

`index.html` also opens by itself and reads hands and moves in the browser, without Shape, Motion and teaching.

## Known limits

- OpenCV 5 does not yet return every output of these two networks, so Kairo uses OpenCV 4.
- Touching or blurred fingers fool the outline reader. The joints usually survive.
- Closed fists seen from behind are still lost at times.
- Distance assumes a common webcam lens and an adult hand, so it is a good guess, not a ruler.
- Accuracy has been checked on short clips, not yet on many people.

The two hand networks come from Google's MediaPipe, and the real hand recordings from Kazuhito Takahashi's and Nikita Kiselov's gesture project, both under the Apache License 2.0. See [models/NOTICE.md](models/NOTICE.md). The earlier game version lives on in the `game-v1` branch.

Some effects flash brightly. Reduced-motion settings turn the flashes off.
