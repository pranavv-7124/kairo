<div align="center">

# Kairo

**Your hands write the code. The code casts the move.**

An original anime-intensity fighting game played with bare hands in front of a webcam.

![A team combo lands on the Tollkeeper](docs/shots/combo.webp)

</div>

## Three fighters, three stages each

| Vulka, the forge giant | Yura, the moth duelist |
|---|---|
| ![Vulka transformed](docs/shots/vulka.webp) | ![Yura transformed](docs/shots/yura.webp) |

| Oriel, the star reader: The Ringed Night | Yura: Hollow Moon |
|---|---|
| ![A ringed planet over a dark sea](docs/shots/ringed-night.webp) | ![A pale moon over a dark sea](docs/shots/hollow-moon.webp) |

Every fighter has their own energy, sound, move set, transformations and ultimate.

## Fight the Tollkeeper

![The Tollkeeper, a cracked iron bell with chained arms](docs/shots/boss.webp)

Parry its fire by touching it, tag between heroes with a swipe, and chain two heroes for one of six team combos. Hold both fists at full power and all three strike together.

Three levels, parry streaks that heal and hit harder, and a best time to beat on each level.

## Poses are code

Each finger pose is a token in a small language. It compiles live on screen and can be edited while playing.

```
fist > open: burst "Caldera" size=1.25
fist > peace > open: sunder "Sundered Sky"
pinch + pinch: rift "Torn Horizon"
```

## Under the hood

- **Tracking** runs in two Web Workers (MediaPipe Hands and Selfie Segmentation), so it never blocks the video.
- **Fire** is a real-time fluid simulation on the GPU, fed by the outline of the player's body.
- **Picture** is HDR with bloom, gravitational lensing, shockwave refraction and impact frames, written in GLSL for WebGL 2.
- **Webcam** is shown natively with the effects layered on top, and effect quality adapts to the machine.
- **Sound** is synthesised live with Web Audio. There are no audio files.
- **Privacy:** video never leaves the device.
- **Recovery:** the fight pauses when the tab is hidden, and the picture comes back after a graphics reset or a webcam unplug.

Plain JavaScript, GLSL and one HTML file. No framework and no build step.

## Play

Open `index.html` in Chrome, allow the camera, and hold a fist. No camera? Choose **Try with mouse**.

Press `P` to pause, `M` for the move list and `R` to record a clip with sound.

Contains bright flashes. Reduced-motion settings turn them off.
