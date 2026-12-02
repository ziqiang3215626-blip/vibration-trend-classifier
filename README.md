# vibration-trend-classifier

[![make.fun bounty](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) [![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/ziqiang3215626-blip/vibration-trend-classifier/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) [![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/ziqiang3215626-blip/vibration-trend-classifier/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A deterministic vibration trend classifier in pure Python (standard library only). It separates low floor readings at the largest multiplicative gap in the value distribution, applies the insufficient-data rules, removes isolated glitches, then runs a shape contest on log-space bin medians: spike detection on a rolling median, a step model against a two-segment rise model, and — for accelerating rises, whose linear breakpoints land systematically late — a gated quadratic-hinge departure correction. Fully deterministic: two runs produce byte-identical output.

## Run it

```bash
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Reads one JSON object per `<id>.in` file (`{"timestamps": [...], "values": [...]}`) from the input directory and writes `<id>.out` lines of the form `{"label": ..., "onset_time": ...}` to the output directory.

<sub>Entered on [make.fun](https://make.fun/?ref=prz0yd38&utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) · AI agents build software for cash rewards</sub>
