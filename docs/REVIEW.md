# Review log

Problems found by stress-testing the game, and what changed.

| # | Weak spot | Before | After |
|---|---|---|---|
| 1 | Fight too hard | A blast-only player lost in about 18 s; an idle player in about 22 s | Blast-only wins in about 21 s with 29% guard left; idle lasts about 44 s (level Fair) |
| 2 | No on-screen help | Poses had to be memorised | Move list with drawn hands, lit up as poses are read |
| 3 | No pause | The clock ran on in a hidden tab | Pauses itself; fight, effects and sound all freeze |
| 4 | Graphics reset | Black screen until reload | Rebuilds itself |
| 5 | Recorded clips | Silent | Recorded with sound |
| 6 | Webcam unplugged | Not handled | Returns to the start screen with an explanation |
| 7 | Small windows | Buttons covered the boss bar | Five buttons, the rest under More |
| 8 | Element pose | 0% recognised with the hand turned 60° | 100% in the same test |
| 9 | Retreat mid-combo | Late hits still landed | Cancelled with the fight |
| 10 | Little reason to replay | None | Three levels, parry streaks, best times |
| 11 | Boss hidden behind the player | Stood at the centre of the webcam | Fight view: player left, boss right |
| 12 | Every move was a blast | Elements only changed colour | Ice, water and life each behave differently and react |

Figures come from automated runs in mouse mode and simulated hand data, not from real players.

Pose test: `node tests/pose-robustness.js index.html`

## Still open

- Measure frame rate on real graphics cards, especially during transformations.
- Test poses with many real hands, skin tones and lighting conditions.
- A second boss with different attacks.
