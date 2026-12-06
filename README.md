# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/xxinzian-ship-too/makefun-u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/xxinzian-ship-too/makefun-u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun competition
`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`.

## The task

Given one snapshot of Roblox games — each with its total visits,
favorites, session length, age, and daily visit history — pick the
undervisited games (under 25,000 total visits) most likely to pass
100,000 total visits within 30 days. The answer is a ranked shortlist
of at most 10 game ids, and an empty list is a legitimate answer when
nothing is breaking out.

## How the ranking works

`main.ts` (Node 22, standard library only, fully deterministic) blends
two models that were both fitted on the 12 public practice snapshots:

- a logistic regression, and
- a compact gradient-boosted ensemble of 60 depth-2 trees.

Each model scores every eligible game; the submission order averages
the two models' rank positions, with ties broken first by mean model
probability and then by recent level. How many names make the list is
decided from the week itself: the drift of established games (last-day
/ first-day daily visits of games with 25,000+ visits) tells quiet
weeks from viral ones, and weeks whose established games are sliding
get an empty list.

The signals that carry the most weight (full list in `BUILD_NOTES.md`):

- recent level — the median of the last 5 daily counts;
- sturdy growth — the log-linear slope of 3-day moving averages;
- favorites share and session length, i.e. staying power;
- an age sweet spot around 10–60 days since release;
- a spike penalty, plus the shape of the last few days (slope over the
  final 5 days, mean of the last 3 days / the 7-day peak, final day /
  the 7-day peak) — the part that tells a game still climbing apart
  from a one-day spike already fading.

No randomness, no network, no clock; the same snapshot always yields
the same list.

## Running it

```
node --experimental-strip-types main.ts
```

By default it reads `/input/<id>.in` (or `$MAKEFUN_INPUT_DIR`) and
writes `{"ranked": [...]}` to `/output/<id>.out` (or
`$MAKEFUN_OUTPUT_DIR`). Passing an input file or directory as the
first argument works for local runs. The kit's local grading and check
commands are:

```
node cli/makefun.mjs grade-local --kit <kit> --bot <repo> --driver process
node cli/makefun.mjs check --kit <kit> --repo <repo>
```

## Results on the practice set

Development-set result (leave-one-case-out): all 12 practice cases
pass the 0.4 bar, and the example passes. Per-case scores and the
leave-one-case-out estimate are recorded in `BUILD_NOTES.md`.
<sub>Entered on [make.fun](https://make.fun/?ref=e1ep60xs&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>
