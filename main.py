#!/usr/bin/env python3
"""Undervisited Radar -- rank the next breakout.

Reads every /input/<id>.in JSON snapshot and writes /output/<id>.out with
{"ranked": [...]}: at most 10 eligible game ids (visits < 25,000), the games
most likely to reach 100,000 visits within 30 days, likeliest first.  An
empty list is written when the week shows no breakout signature.

The scorer is a logistic regression over 25 engineered features.  Its
weights, means and scales live in model.json beside this file.  Every feature
is standardized as (x - mu) / sd before the dot product with W (sd <= 0 is
treated as 1.0 to avoid division by zero).  The number of picks follows the
platform-wide drift: quiet weeks get none, stronger weeks get 3, 6 or 10.

Deterministic, stdlib only, no network, no randomness.  Handles malformed
snapshots defensively (missing fields, empty daily_visits, non-dict games).
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model.json")
FEATURE_COUNT = 25


def load_model():
    with open(MODEL_PATH, "r", encoding="utf-8") as fh:
        model = json.load(fh)
    w = model.get("W", [])
    mu = model.get("mu", [])
    sd = model.get("sd", [])
    if not (len(w) == len(mu) == len(sd) == FEATURE_COUNT):
        raise ValueError("model.json must hold 25 weights, means and scales")
    # Guard against zero/invalid scales to keep scoring numerically safe.
    sd = [1.0 if not isinstance(s, (int, float)) or s <= 0 else float(s) for s in sd]
    return [float(x) for x in w], [float(x) for x in mu], sd


W, MU, SD = load_model()


def median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    if n % 2:
        return ordered[n // 2]
    return (ordered[n // 2 - 1] + ordered[n // 2]) / 2


def slope(values, x0=0):
    """Least-squares slope of values against x = x0, x0+1, ..."""
    n = len(values)
    if n == 0:
        return 0.0
    mean_y = sum(values) / n
    mean_x = x0 + (n - 1) / 2
    num = 0.0
    den = 0.0
    for i, y in enumerate(values):
        dx = (x0 + i) - mean_x
        num += dx * (y - mean_y)
        den += dx * dx
    return num / den if den else 0.0


def daily_counts(g):
    """Return non-negative, finite daily counts; malformed entries become 0."""
    if not isinstance(g, dict):
        return []
    raw = g.get("daily_visits", [])
    if not isinstance(raw, list):
        return []
    counts = []
    for x in raw:
        try:
            x = float(x)
        except (TypeError, ValueError):
            x = 0.0
        counts.append(x if math.isfinite(x) and x > 0 else 0.0)
    return counts


def daily_length(games):
    return max((len(daily_counts(g)) for g in games), default=0)


def platform_sums(games, n):
    sums = [0.0] * n
    for g in games:
        dv = daily_counts(g)
        for i in range(min(n, len(dv))):
            sums[i] += dv[i]
    return sums


def platform_norm(games):
    """Each day's total visits across all games, divided by the mean, floored."""
    n = daily_length(games)
    if n == 0:
        return []
    sums = platform_sums(games, n)
    mean = sum(sums) / n or 1.0
    return [max(x / mean, 0.15) for x in sums]


def platform_ratio(games):
    """Last-three-day mean of the platform total over its first-three-day mean."""
    n = daily_length(games)
    if n == 0:
        return 1.0
    sums = platform_sums(games, n)
    first3 = sum(sums[:3]) / 3
    last3 = sum(sums[-3:]) / 3
    return last3 / max(first3, 1e-9)


def safe_number(value, default=0.0):
    """Coerce a JSON scalar to a finite float, or return the default."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def features(g, pr, pn):
    raw = daily_counts(g)
    dv = [raw[i] / pn[i] for i in range(min(len(raw), len(pn)))]
    if not dv:
        dv = [0.0]
    visits = safe_number(g.get("visits", 0))
    favorites = safe_number(g.get("favorites", 0))
    session = safe_number(g.get("avg_session_min", 0.0))

    active_days = sum(1 for x in raw if x > 0)
    last3_active = [x for x in raw[-3:] if x > 0]
    last3_mean = sum(last3_active) / len(last3_active) if last3_active else 0.0

    r5 = median(dv[-5:]) if active_days > 4 else last3_mean
    r10 = median(dv[-10:]) or 1.0
    log_dv = [math.log1p(x) for x in dv]
    lslope = slope(log_dv)
    lslope8 = slope(log_dv[-8:], len(log_dv) - 8)
    peak = max(dv[-7:]) or 1.0
    decline = dv[-1] / peak
    spike = max(dv[-3:]) / r10
    grow = (r5 + 1) / (r10 + 1)
    rise = dv[-1] / (r5 + 1)
    fav_ratio = favorites / max(visits, 1)
    session_norm = min(session, 45) / 45

    new = 1.0 if active_days <= 4 else 0.0
    old = 1.0 - new

    return [
        1.0,                                                   # 0 bias
        new,                                                   # 1 new launch
        math.log1p(r5) / 5 * old,                              # 2
        math.log1p(r10) / 5 * old,                             # 3
        lslope * old,                                          # 4
        lslope8 * old,                                         # 5
        min(decline, 2) / 2 * old,                             # 6
        math.log(max(spike, 0.05)) / 3 * old,                  # 7
        math.log1p(visits) / 12 * old,                         # 8
        min(fav_ratio * 20, 2) / 2 * old,                      # 9
        session_norm * old,                                    # 10
        math.log1p(last3_mean) / 5 * new,                      # 11
        lslope8 * new,                                         # 12
        min(decline, 2) / 2 * new,                             # 13
        math.log(max(spike, 0.05)) / 3 * new,                  # 14
        min(active_days, 4) / 4 * new,                         # 15
        session_norm * new,                                    # 16
        min(fav_ratio * 20, 2) / 2 * new,                      # 17
        math.log1p(visits) / 12 * new,                         # 18
        pr,                                                    # 19
        pr * lslope * old,                                     # 20
        pr * math.log1p(last3_mean) / 5 * new,                 # 21
        math.log1p(max(grow - 1, 0)) * old,                    # 22
        math.log1p(favorites) / 8,                             # 23
        math.log1p(max(rise - 1, 0)) * old,                    # 24
    ]


def week_pick_count(pr):
    if pr < 1.09:
        return 0
    if pr < 1.24:
        return 3
    if pr < 1.42:
        return 6
    return 10


def rank_board(snapshot):
    games = snapshot.get("games") if isinstance(snapshot, dict) else None
    if not isinstance(games, list) or not games:
        return []
    pr = platform_ratio(games)
    pn = platform_norm(games)
    scored = []
    for g in games:
        if not isinstance(g, dict):
            continue
        gid = g.get("id")
        if not isinstance(gid, str):
            continue
        raw_visits = g.get("visits", 0)
        # A NaN total would slip past the `< 25000` test, so reject non-finite
        # totals outright; malformed/missing totals safely fall back to zero.
        if isinstance(raw_visits, float) and not math.isfinite(raw_visits):
            continue
        visits = safe_number(raw_visits, default=0.0)
        if visits >= 25000:  # eligibility is strictly under 25,000 visits
            continue
        f = features(g, pr, pn)
        z = W[0]
        for i in range(1, FEATURE_COUNT):
            z += W[i] * ((f[i] - MU[i]) / SD[i])
        scored.append((z, gid))
    scored.sort(key=lambda item: (-item[0], item[1]))
    # Keep the best-scoring entry per id so a duplicated game record can never
    # produce duplicate picks (which the checker rejects).  A quiet week still
    # asks for zero picks, so return early rather than emitting the first game.
    limit = week_pick_count(pr)
    if limit <= 0:
        return []
    picks = []
    seen = set()
    for _, gid in scored:
        if gid in seen:
            continue
        seen.add(gid)
        picks.append(gid)
        if len(picks) >= limit:
            break
    return picks


def main():
    in_dir = os.environ.get("RADAR_INPUT_DIR", "/input")
    out_dir = os.environ.get("RADAR_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8-sig") as fh:
                ranked = rank_board(json.load(fh))
        except Exception:
            ranked = []
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}))


if __name__ == "__main__":
    main()
