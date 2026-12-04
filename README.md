# Undervisited Radar — Roblox breakout forecaster

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ajikaka77/undervisited-radar-roblox/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ajikaka77/undervisited-radar-roblox/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Offline forecaster for make.fun's "Undervisited Radar" bounty: given one JSON
snapshot of Roblox game records, it ranks the games under 25,000 total visits
that are most likely to pass 100,000 visits within the following 30 days.

`main.py` reads every `/input/<id>.in` snapshot and writes `/output/<id>.out`
with `{"ranked": [...]}` (at most 10 game ids, likeliest first, empty when the
week shows no breakout signature).

The model is a logistic regression over 25 engineered features fitted on the
bounty's 12 public practice snapshots with known outcomes: log-space trend and
recent-window slopes, spike and consistency penalties (a single-day spike that
fades is rejected), platform-relative levels and slopes (a viral week lifts
every game; only games outgrowing the platform are ranked), separate feature
regimes for brand-new launches and established games, plus favorites share,
session length and total-visit scale. The number of picks adapts to the
platform's weekly drift, which separates quiet, normal and viral weeks from
weeks where nothing breaks out.

Fully deterministic (no randomness, no network, no wall-clock), pure
stdlib Python 3.13; runs well inside the 2-second-per-test cap.

## Run it

```sh
python3 main.py   # reads /input/*.in, writes /output/*.out
```

---

<sub>Entered on [make.fun](https://make.fun/?ref=ajikaka77&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>
