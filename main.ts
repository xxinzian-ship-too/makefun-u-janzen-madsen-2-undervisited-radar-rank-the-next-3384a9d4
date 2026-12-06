// Undervisited Radar — spot the next Roblox breakout before it happens.
//
// Usage: node --experimental-strip-types main.ts
// The program reads one snapshot file (/input/<id>.in) listing Roblox
// games with their daily visit histories, and writes a single JSON
// object, {"ranked": [...]}, to /output/<id>.out. Only the Node 22
// standard library is used. Every run is fully deterministic: no random
// numbers, no network calls, no clock reads, and no ordering that
// depends on the environment.
//
// Approach: two fitted models vote together — a logistic regression and
// a compact gradient-boosted ensemble of 60 depth-2 trees, both fitted
// on the 12 public practice snapshots. Each model scores every eligible
// game; the submission order blends the two models' rank positions. How
// many names make the list depends on the week itself (see
// predictPickCount): calm weeks earn a short list, frenzied weeks up to
// ten names, and weeks where the established titles are sliding get an
// empty list, because nothing is breaking out.
//
// What each game is judged on (see buildFeatureVector): a sturdy recent
// level (median of the last five daily counts), sturdy growth (the
// log-linear trend of three-day moving averages), the ratio of late to
// early medians, the share of visits that became favorites, typical
// session length, an age sweet spot (titles roughly ten to sixty days
// old hold their growth best), a penalty for lone spikes, and — most
// telling — the shape of the last few days: the slope over the final
// five days, the mean of the last three days against the seven-day peak,
// and the final day against that same peak. Those last three separate
// games still climbing from one-day wonders already fading. Fresh
// launches with only a handful of nonzero days are judged mainly on
// their recent level.

import { readdirSync, readFileSync, writeFileSync, mkdirSync, existsSync, statSync } from "node:fs";
import { join, basename } from "node:path";

// ---------------------------------------------------------------------------
// Tunables that define the task itself. A game counts as a candidate while
// it sits below ELIGIBLE_MAX_VISITS total visits; a breakout means reaching
// BREAKOUT_TARGET visits within BREAKOUT_DAYS days; no list ever exceeds
// MAX_PICKS names.
// ---------------------------------------------------------------------------
const ELIGIBLE_MAX_VISITS = 25000;
const BREAKOUT_TARGET = 100000;
const BREAKOUT_DAYS = 30;
const MAX_PICKS = 10;

// ---------------------------------------------------------------------------
// The fitted model: a logistic regression plus a gradient-boosted tree
// ensemble, both trained on the 12 public practice snapshots (derivation
// in BUILD_NOTES.md). The 21 features, in order:
// loglev, rls_c, gr, fav, sess_c, age_sweet, age_band, spike_pen, spike_c,
// levneed, npts, accel_c, logvis, week_trend_big, week_share, rec_slope,
// decay, last1_over_max, days_since_max, is_new, log_last1.
// center/spread standardize each feature; logitWeights holds the
// regression coefficients (last entry is the intercept); boostIntercept /
// boostRate / boostTrees describe the tree ensemble.
// ---------------------------------------------------------------------------

// One boosted tree per line, written out in preorder so the whole
// ensemble stays readable without pages of nested brackets. A split node
// is written as two tokens, "s<feature>" followed by its cutoff, and a
// leaf is a single token "l<value>". Tokens are separated by spaces.
// Reading a line left to right rebuilds the tree: after a split come its
// left subtree and then its right subtree, each in the same form.
type BoostTree = ReadonlyArray<unknown>;

function decodeBoostTree(line: string): BoostTree {
  const tokens = line.split(" ");
  let cursor = 0;
  const buildNode = (): BoostTree => {
    const token = tokens[cursor++];
    if (token.startsWith("l")) return ["l", Number(token.slice(1))];
    const feature = Number(token.slice(1));
    const cutoff = Number(tokens[cursor++]);
    const left = buildNode();
    const right = buildNode();
    return ["s", feature, cutoff, left, right];
  };
  return buildNode();
}

const BOOST_TREE_TEXT: string[] = [
  "s15 0.500401 s10 -2.465791 l1.808746 l-0.647382 s0 0.848931 l-0.147191 l6.212302",
  "s13 0.849408 s0 1.022078 l-0.857853 l0.763425 s3 0.103859 l0.059606 l3.019851",
  "s20 1.07044 s2 2.028072 l-0.709607 l1.027734 s17 0.420287 l-0.551389 l3.106474",
  "s20 0.57978 s14 0.733471 l-0.980431 l-0.459015 s14 0.500881 l-0.262162 l2.00959",
  "s20 0.57978 s14 0.733471 l-0.971374 l-0.421341 s5 0.853604 l0.065989 l1.807541",
  "s14 0.500881 s0 1.187476 l-0.870993 l0.208297 s18 -0.768083 l1.253048 l-0.090029",
  "s17 0.417197 s19 2.618154 l-0.793313 l0.288843 s3 -0.246059 l-0.400057 l1.085205",
  "s2 0.825277 s10 -1.72096 l0.542422 l-0.72314 s16 -0.124272 l-0.73027 l1.494938",
  "s14 0.052305 s9 1.177528 l-0.914559 l0.141308 s4 0.223916 l-0.190389 l0.832314",
  "s20 0.310259 s9 -0.485014 l-0.95247 l-0.498656 s2 -0.216192 l-0.915262 l0.62184",
  "s17 0.253365 s16 0.350182 l-0.8612 l-0.044054 s2 2.092035 l-0.050685 l1.859412",
  "s3 0.110707 s15 0.880754 l-0.655583 l0.058599 s2 -0.406608 l-0.847188 l0.573116",
  "s17 -0.405156 l-0.870981 s2 1.785664 l-0.160745 l1.31726",
  "s17 -0.405156 s9 -0.421129 l-0.360713 l-0.922546 s2 1.785664 l-0.140186 l1.041616",
  "s13 -0.653697 l-0.921131 s0 0.479193 l-0.358922 l0.439675",
  "s20 0.310259 s0 -0.097669 l-0.931574 l-0.355951 s17 -0.52867 l-0.876652 l0.42258",
  "s20 0.310259 s9 -0.485014 l-0.917006 l-0.323617 s3 -0.278594 l-0.458113 l0.553372",
  "s20 0.310259 s0 -0.097669 l-0.901591 l-0.29474 s4 0.975604 l-0.067452 l0.84002",
  "s20 0.180215 s4 0.524591 l-0.885553 l-0.248298 s17 -0.56221 l-0.868762 l0.268608",
  "s2 -0.412104 l-0.895757 s20 1.1859 l-0.225234 l0.499907",
  "s8 1.923617 s20 1.199818 l-0.252856 l0.609917 s7 0.112518 l0.003561 l-0.927581",
  "s13 -0.653697 l-0.910665 s3 -0.325191 l-0.421064 l0.345923",
  "s4 0.389287 s9 0.612844 l-0.600511 l0.100986 s15 1.972465 l0.417377 l-0.770489",
  "s13 -0.653697 l-0.89205 s20 0.20518 l-0.572616 l0.225376",
  "s10 -2.465791 s14 0.052305 l-0.291894 l1.462477 s1 0.902346 l-0.3597 l0.229298",
  "s3 -0.876627 s0 -1.414442 l0.172949 l-0.792299 s8 2.220753 l0.2112 l-0.751834",
  "s14 0.500881 s0 1.187476 l-0.69446 l0.097915 s7 1.296652 l0.242461 l-0.794007",
  "s17 -0.405156 s20 -0.434578 l0.165133 l-0.847574 s20 -0.212008 l-0.815379 l0.161593",
  "s3 -0.876627 s0 -1.414442 l0.168142 l-0.753854 s14 0.052305 l-0.387817 l0.222106",
  "s13 -0.653697 l-0.852408 s8 2.031917 l0.149965 l-0.693732",
  "s13 -0.653697 l-0.82949 s4 -0.993819 l-0.585705 l0.15704",
  "s13 -0.653697 l-0.806204 s3 -0.87457 l-0.563952 l0.136791",
  "s10 -2.465791 s14 0.052305 l-0.247786 l1.050784 s1 0.902346 l-0.326175 l0.202351",
  "s2 -0.412104 l-0.851643 s7 0.302825 l0.141558 l-0.808483",
  "s2 -0.412104 l-0.827089 s3 -0.317531 l-0.319647 l0.198488",
  "s2 -0.412104 l-0.802237 s20 1.1859 l-0.183538 l0.326255",
  "s4 0.96057 s5 1.02681 l-0.34747 l0.262736 s10 0.016979 l0.885989 l-0.021465",
  "s2 -0.412104 l-0.779872 s2 1.941324 l-0.097817 l0.447606",
  "s7 -0.165025 s4 -0.076759 l-0.279374 l0.215565 s7 0.112518 l0.068946 l-0.802229",
  "s13 -0.653697 l-0.775577 s12 -1.120388 l-0.608434 l0.111922",
  "s10 -2.465791 s3 -0.148018 l-0.072136 l1.059759 s2 0.854208 l-0.284581 l0.18927",
  "s20 0.180215 s18 0.135887 l-0.847737 l0.32816 s12 -0.128488 l0.505584 l-0.119169",
  "s2 -0.412104 l-0.745736 s1 -0.405398 l0.46002 l-0.060093",
  "s8 1.923617 s20 1.199818 l-0.185321 l0.355842 s2 -0.127297 l0.159592 l-0.781339",
  "s4 -0.993819 s8 0.342817 l-0.825729 l0.046164 s17 -0.981432 l-0.675634 l0.110012",
  "s4 0.96057 s2 0.789076 l-0.380469 l0.158809 s4 1.291313 l0.811915 l-0.06385",
  "s13 -0.653697 l-0.740902 s3 -0.87457 l-0.478934 l0.114202",
  "s2 -0.412104 l-0.712708 s20 1.1859 l-0.147698 l0.24724",
  "s12 -1.093418 s12 -2.108808 l0.168913 l-0.76398 s12 -0.018159 l0.325836 l-0.109462",
  "s7 1.232797 s16 0.484268 l0.261954 l-0.125786 l-0.712137",
  "s12 -1.093418 s3 1.511592 l-0.740716 l0.150672 s3 -0.87333 l-0.449395 l0.102305",
  "s7 1.232797 s20 1.189125 l-0.163622 l0.267604 l-0.68853",
  "s13 -0.653697 l-0.722437 s9 1.04103 l-0.080779 l0.314945",
  "s4 0.96057 s5 1.02681 l-0.281402 l0.192171 s4 1.722782 l0.566669 l-0.201344",
  "s13 0.849408 s2 0.94727 l-0.428827 l0.358943 s15 0.233191 l0.660563 l-0.076739",
  "s1 1.258356 s15 0.190637 l0.201398 l-0.35196 s15 0.221297 l-0.447891 l0.491834",
  "s2 -0.412104 l-0.688888 s12 1.404997 l-0.015898 l0.730146",
  "s13 -0.653697 l-0.684965 s4 0.72003 l-0.099974 l0.257342",
  "s2 -0.412104 l-0.665243 s2 1.941324 l-0.07745 l0.340041",
  "s17 -0.981432 l-0.6678 s11 -0.295239 l0.406733 l-0.087275",
];

const FITTED_MODEL = {
  center: [
    1.889665, 0.054621, 0.137987, 0.052467,
    13.410581, -0.570105, 0.433978, 1.052335,
    1.4306, 0.079893, 11.931613, 0.009053,
    3.50054, 1.116902, 0.267527, 0.005967,
    0.703943, 0.738581, 2.699355, 0.127312,
    2.053134
  ],
  spread: [
    0.785832, 0.10956, 0.638263, 0.029847,
    6.651695, 0.412907, 0.495622, 4.619412,
    0.706697, 0.123758, 4.02776, 0.115531,
    0.571093, 0.290247, 0.079332, 0.159975,
    0.194772, 0.243095, 2.212462, 0.333322,
    0.68228
  ],
  logitWeights: [
    -0.028687, 0.102654, 0.558492, 0.303143,
    0.300272, -0.027722, 0.316123, -0.536802,
    -0.04798, 0.076989, -0.160062, -0.037008,
    0.309713, 0.198697, 0.357518, 0.210252,
    -0.117962, 0.437539, -0.0459, 0.241548,
    0.660131, -4.570077
  ],
  boostIntercept: -3.502284,
  boostRate: 0.15,
  boostTrees: BOOST_TREE_TEXT.map(decodeBoostTree),
};

// ---------------------------------------------------------------------------
// Small numeric helpers (all pure and deterministic).
// ---------------------------------------------------------------------------
function middleValue(values: number[]): number {
  if (values.length === 0) return 0;
  const s = [...values].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function average(values: number[]): number {
  if (values.length === 0) return 0;
  let t = 0;
  for (const v of values) t += v;
  return t / values.length;
}

function boundValue(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

function logistic(z: number): number {
  const c = boundValue(z, -30, 30);
  return 1 / (1 + Math.exp(-c));
}

// Slope of the best-fit line through log(values) plotted against the day
// index, using only the positive entries. Yields 0 when too few usable
// points exist (fewer than minPoints, or fewer than 3 for the
// moving-average version below).
function logLinearSlope(values: number[], minPoints: number): number {
  let n = 0;
  let sumX = 0;
  let sumY = 0;
  let sumXX = 0;
  let sumXY = 0;
  for (let i = 0; i < values.length; i++) {
    if (values[i] <= 0) continue;
    const y = Math.log(values[i]);
    n++;
    sumX += i;
    sumY += y;
    sumXX += i * i;
    sumXY += i * y;
  }
  if (n < minPoints) return 0;
  const denom = n * sumXX - sumX * sumX;
  return denom === 0 ? 0 : (n * sumXY - sumX * sumY) / denom;
}

// Sturdy growth: the log-linear slope of three-day moving averages,
// which smooths away single-day noise before measuring the trend.
function smoothedGrowthSlope(daily: number[]): number {
  const ma: number[] = [];
  for (let i = 0; i + 2 < daily.length; i++) {
    ma.push((daily[i] + daily[i + 1] + daily[i + 2]) / 3);
  }
  return logLinearSlope(ma, 3);
}

interface GameSnapshot {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

interface WeekContext {
  platformDrift: number;
  climberShare: number;
}

function summarizeWeek(allGames: GameSnapshot[]): WeekContext {
  let establishedFirst = 0;
  let establishedLast = 0;
  let climbers = 0;
  let candidates = 0;
  for (const game of allGames) {
    const series = game.daily_visits;
    if (!series || series.length === 0) continue;
    if (game.visits >= ELIGIBLE_MAX_VISITS) {
      // Only finite, non-negative endpoints count: a single NaN /
      // Infinity / negative daily value used to poison the established
      // totals and flip the whole week-kind estimate (and hence the
      // list size).
      const firstDay = Number.isFinite(series[0]) ? Math.max(0, series[0]) : 0;
      const lastDay = Number.isFinite(series[series.length - 1]) ? Math.max(0, series[series.length - 1]) : 0;
      establishedFirst += firstDay;
      establishedLast += lastDay;
    } else {
      candidates++;
      const slope = smoothedGrowthSlope(series);
      if (Number.isFinite(slope) && slope > 0.1) climbers++;
    }
  }
  return {
    platformDrift: establishedFirst > 0 ? establishedLast / establishedFirst : 1.0,
    climberShare: candidates > 0 ? climbers / candidates : 0,
  };
}

// The shape of a game's last few days: how fast it is still rising, how
// far its recent days sit below the week's peak, and how long ago that
// peak happened. Together these tell a game that is still climbing apart
// from one that spiked once and is already sliding.
function recentShape(series: number[]): {
  slope: number;
  decay: number;
  lastOverPeak: number;
  daysSincePeak: number;
} {
  const last7 = series.slice(-7);
  const last5 = series.slice(-5);
  const last3 = series.slice(-3);
  const peak = last7.length > 0 ? Math.max(...last7) : 0;
  let peakPosition = -1;
  for (let i = last7.length - 1; i >= 0; i--) {
    if (last7[i] === peak) {
      peakPosition = i;
      break;
    }
  }
  return {
    slope: boundValue(logLinearSlope(last5, 3), -0.5, 0.5),
    decay: peak > 0 ? average(last3) / peak : 0,
    lastOverPeak: peak > 0 ? series[series.length - 1] / peak : 0,
    daysSincePeak: peakPosition >= 0 ? last7.length - 1 - peakPosition : 0,
  };
}

// The 21-number feature vector for one game, in FITTED_MODEL order.
function buildFeatureVector(game: GameSnapshot, weekCtx: WeekContext): number[] {
  const series = game.daily_visits;
  const last7 = series.slice(-7);
  const last5 = series.slice(-5);
  const growthSlope = smoothedGrowthSlope(series);
  const level = middleValue(last5);
  const levelWeek = middleValue(last7);
  const spike = levelWeek > 0 ? Math.max(...last7) / levelWeek : 0;
  const activeDays = series.filter((v) => v > 0);
  const earlyLevel = middleValue(activeDays.slice(0, 5));
  const lateLevel = middleValue(activeDays.slice(-5));
  const lateEarlyGrowth = boundValue(Math.log((lateLevel + 1) / (earlyLevel + 1)), -1, 2.5);
  const favShare = game.visits > 0 ? game.favorites / game.visits : 0;
  const dailyNeed = (BREAKOUT_TARGET - game.visits) / BREAKOUT_DAYS;
  const age = game.days_since_release;
  const acceleration = boundValue(logLinearSlope(last7, 2) - logLinearSlope(series.slice(0, 7), 2), -0.3, 0.3);
  const shape = recentShape(series);
  return [
    Math.log10(level + 1), // loglev
    boundValue(growthSlope, -0.1, 0.3), // rls_c
    lateEarlyGrowth, // lateEarlyGrowth
    favShare, // favShare
    Math.min(game.avg_session_min, 25), // sess_c
    -Math.abs(Math.log10(age) - Math.log10(25)), // age_sweet
    age >= 10 && age <= 60 ? 1 : 0, // age_band
    Math.max(0, spike - 2.5), // spike_pen
    Math.min(spike, 3), // spike_c
    dailyNeed > 0 ? Math.min(level / dailyNeed, 1) : 0, // levneed
    activeDays.length, // npts
    acceleration, // accel_c
    Math.log10(game.visits + 1), // logvis
    weekCtx.platformDrift, // week_trend_big
    weekCtx.climberShare, // week_share
    shape.slope, // rec_slope
    shape.decay, // decay
    shape.lastOverPeak, // last1_over_max
    shape.daysSincePeak, // days_since_max
    activeDays.length <= 4 ? 1 : 0, // is_new
    Math.log10(series[series.length - 1] + 1), // log_last1
  ];
}

// ---------------------------------------------------------------------------
// Scoring: a logistic regression plus a gradient-boosted tree ensemble,
// blended by averaging their rank positions.
// ---------------------------------------------------------------------------
function normalizeFeatures(feats: number[]): number[] {
  return feats.map((v, i) => (v - FITTED_MODEL.center[i]) / FITTED_MODEL.spread[i]);
}

function logitProbability(features: number[]): number {
  let z = FITTED_MODEL.logitWeights[FITTED_MODEL.logitWeights.length - 1];
  for (let i = 0; i < features.length; i++) z += FITTED_MODEL.logitWeights[i] * features[i];
  return logistic(z);
}

// Walk one boosted tree down to its leaf: a split node sends the sample
// left or right by comparing one standardized feature against a cutoff,
// and a leaf node yields its value.
function walkTree(boostTree: BoostTree, x: number[]): number {
  if (boostTree[0] === "l") return boostTree[1] as number;
  const featureIndex = boostTree[1] as number;
  const cutoff = boostTree[2] as number;
  const next = (x[featureIndex] < cutoff ? boostTree[3] : boostTree[4]) as BoostTree;
  return walkTree(next, x);
}

function boostProbability(features: number[]): number {
  let f = FITTED_MODEL.boostIntercept;
  for (const boostTree of FITTED_MODEL.boostTrees) f += FITTED_MODEL.boostRate * walkTree(boostTree, features);
  return logistic(f);
}

// Turn raw model probabilities into rank positions in (0, 1]: the best
// game gets 1, the worst gets 1/n. Ties keep snapshot order, which is
// deterministic because the snapshot order itself is fixed.
function rankWeights(scores: number[]): number[] {
  const weights = new Array<number>(scores.length).fill(0);
  scores
    .map((score, i) => ({ score, i }))
    .sort((a, b) => b.score - a.score)
    .forEach((entry, position) => {
      weights[entry.i] = 1 - position / scores.length;
    });
  return weights;
}

// How many breakouts to expect, judged from the platform drift of the
// established games (visits at or above ELIGIBLE_MAX_VISITS): the ratio
// of their last-day to first-day daily visits. Practice weeks: no-breakout
// weeks sit at 0.81-0.82, quiet weeks at 0.93-1.03, normal weeks at
// 1.02-1.21, viral weeks at 1.36-1.71.
function predictPickCount(weekCtx: WeekContext): number {
  const t = weekCtx.platformDrift;
  // A non-finite drift (for example, no usable established-game data)
  // must not fall through to the viral branch; default to a quiet week.
  if (!Number.isFinite(t)) return 3;
  if (t < 0.88) return 0;
  if (t < 1.08) return 3;
  if (t < 1.3) return 6;
  return 12;
}

function pickBreakouts(allGames: GameSnapshot[]): string[] {
  const weekCtx = summarizeWeek(allGames);
  // Only games with a usable daily series can be scored; anything else
  // is skipped rather than risking a bad value (or a crash) for the
  // whole list.
  const candidates = allGames.filter(
    (game) =>
      game.visits < ELIGIBLE_MAX_VISITS &&
      Array.isArray(game.daily_visits) &&
      game.daily_visits.length > 0 &&
      game.daily_visits.every((v) => Number.isFinite(v)),
  );
  if (candidates.length === 0) return [];
  const normalized = candidates.map((game) => normalizeFeatures(buildFeatureVector(game, weekCtx)));
  const logitProbs = normalized.map(logitProbability);
  const boostProbs = normalized.map(boostProbability);
  const logitRanks = rankWeights(logitProbs);
  const boostRanks = rankWeights(boostProbs);
  const blended = logitRanks.map((v, i) => 0.5 * v + 0.5 * boostRanks[i]);
  // Rank-average ties are common (two models, few distinct ranks), so
  // break them deterministically instead of by input order: first by the
  // mean raw model probability, then by robust recent level (median of
  // the last 5 daily counts). This keeps genuinely stronger games ahead
  // of equally-ranked ones rather than leaving the order to snapshot order.
  const avgProb = logitProbs.map((v, i) => 0.5 * v + 0.5 * boostProbs[i]);
  const recentLevel = candidates.map((game) => middleValue(game.daily_visits.slice(-5)));
  const ordering = blended.map((_, i) => i).sort((a, b) => {
    if (blended[b] !== blended[a]) return blended[b] - blended[a];
    if (avgProb[b] !== avgProb[a]) return avgProb[b] - avgProb[a];
    return recentLevel[b] - recentLevel[a];
  });
  const pickCount = Math.min(predictPickCount(weekCtx), MAX_PICKS);
  if (pickCount <= 0) return [];
  return ordering.slice(0, pickCount).map((i) => candidates[i].id);
}

// ---------------------------------------------------------------------------
// Input / output. The grader mounts one case at /input/<id>.in (process
// driver: MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR). An explicit argv[2]
// may name an input file or directory instead, for local runs.
// ---------------------------------------------------------------------------
function locateInput(): { path: string; id: string } | null {
  const given = process.argv[2];
  const searchDirs: string[] = [];
  if (given) {
    try {
      const info = statSync(given);
      if (info.isFile()) {
        return { path: given, id: basename(given).replace(/\.in$/, "") };
      }
      if (info.isDirectory()) searchDirs.push(given);
    } catch {
      // fall through to the standard locations
    }
  }
  if (process.env.MAKEFUN_INPUT_DIR) searchDirs.push(process.env.MAKEFUN_INPUT_DIR);
  searchDirs.push("/input", join(process.cwd(), "input"));
  for (const candidateDir of searchDirs) {
    try {
      if (!existsSync(candidateDir)) continue;
      const matches = readdirSync(candidateDir)
        .filter((f) => f.endsWith(".in"))
        .sort();
      if (matches.length > 0) {
        return { path: join(candidateDir, matches[0]), id: matches[0].replace(/\.in$/, "") };
      }
    } catch {
      // try the next location
    }
  }
  return null;
}

function outputFolder(): string {
  const dirOverride = process.env.MAKEFUN_OUTPUT_DIR;
  if (dirOverride) return dirOverride;
  return "/output";
}

function run(): void {
  const located = locateInput();
  let ranked: string[] = [];
  let id = "answer";
  if (located) {
    id = located.id;
    try {
      const text = readFileSync(located.path, "utf8");
      const snapshot = JSON.parse(text) as { allGames?: GameSnapshot[] };
      const allGames = Array.isArray(snapshot.games) ? snapshot.games : [];
      ranked = pickBreakouts(allGames);
    } catch {
      ranked = [];
    }
  }
  const targetDir = outputFolder();
  try {
    mkdirSync(targetDir, { recursive: true });
  } catch {
    // fall through; the write below will throw and be caught by the caller
  }
  try {
    writeFileSync(join(targetDir, `${id}.out`), JSON.stringify({ ranked }) + "\n", "utf8");
  } catch {
    // Last resort: write next to the working directory.
    try {
      writeFileSync(join(process.cwd(), `${id}.out`), JSON.stringify({ ranked }) + "\n", "utf8");
    } catch {
      // Nothing more can be done; exit non-zero so the failure is visible.
      process.exitCode = 1;
    }
  }
}

run();
