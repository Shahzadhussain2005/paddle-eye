# Roadmap

Work goes in phases. After each one, show the output and test results and get approval before
the next.

- [x] 0. Project setup, download script, README
- [x] 1. Table calibration tool and checks. **Open:** nobody has clicked the real points for
      test_2 yet, so `calibration/test_2.json` does not exist.
- [x] 2. Ball tracking with pretrained BlurBall (results in the README). **Open:** compare the
      weights with the official file when the authors' server is back.
- [ ] 3. Events: bounces, net hits and racket hits from the trajectory. Rules first, a small
      trained model only if rules are not good enough.
- [ ] 4. Strokes: pose estimation, forehand or backhand per hit, left-handed players.
- [ ] 5. Scoring: rally state machine on ITTF rules, "uncertain" instead of guessing, manual
      correction, unit tests.
- [ ] 6. Visuals: smooth trail, bounce ripples, top-down bounce map, scoreboard, rally stats,
      speeds labelled approximate.

## Decisions

- Tune and train on `game_*` videos only. `test_*` videos are for evaluation.
- Never report accuracy that was not measured.
- Training runs on Google Colab, with checkpoints saved to Google Drive.
- Singles first, with code that allows two players per side. Doubles stays marked untested until
  there are labelled doubles clips; OpenTTGames appears to be singles only.

## Next step: phase 3

1. Calibrate test_2 (see the README).
2. Download `game_4` (3.9 GB, the smallest training video) to tune rules on.
3. Improve tracking of a slow ball, which causes 25 of the 34 misses on test_2. One idea to test:
   feed the model frames that are further apart.
4. The `net` label marks the ball crossing the net line, so real net hits need another source, such
   as the rally endings in https://github.com/moamal01/table_tennis_data.
5. test_2 has no backhand strokes, so phase 4 needs other videos.
