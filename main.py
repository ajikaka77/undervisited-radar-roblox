#!/usr/bin/env python3
"""Undervisited Radar — rank the next Roblox breakout.

Reads /input/<id>.in (game snapshot), writes /output/<id>.out with
{"ranked": [...]}: eligible games (visits < 25,000) most likely to pass
100,000 visits within 30 days, likeliest first.

Model: logistic regression on 25 engineered features (log-space trend,
spike/consistency penalties, platform-relative levels & slopes, separate
regimes for brand-new launches vs established games), fitted on the 12
public practice snapshots with known outcomes. Deterministic, no network,
no randomness.
"""
import json
import math
import os

W = [-5.913812978412349, 0.6402468434441482, 1.8395271960272994, 1.4475641089209164, -0.3695372962877756, -0.1352527756954641, 1.894308213647975, 0.08577470083011927, -0.9807722235610649, 0.6241581503145389, 0.16170310858230347, 1.0934006131577303, -1.2453970214258556, 0.570211733197005, 1.2012478321997588, 0.596799641046647, 0.3150914038049882, 0.3948833186188219, 0.5505701489192767, 0.8819425177037669, 0.10866544923332697, 0.11418080834679635, 0.4731601147443815, -0.04130632418972599, -0.22961967935461847]
MU = [0, 0.12731182795698925, 0.7695798242662379, 0.7620763835346227, 0.055972442388534334, 0.02970809714226283, 0.288380254285402, 0.08486545738424614, 0.6007646660939244, 0.44435973384773864, 0.27095053763440924, 0.1446998872376275, 0.11246020439491726, 0.05424233816266081, 0.2461910662551247, 0.08376344086021506, 0.037786379928315406, 0.06352884073736234, 0.07092621622487581, 1.3522636264395975, 0.0764489005662088, 0.19173271802299094, 0.11162786477098798, 0.6211193506504299, 0.10703440130445976]
SD = [0, 0.33332195610135823, 0.40601921568768384, 0.3935870007130495, 0.1776408529095931, 0.20238549646324336, 0.158751122850504, 0.21931631063007864, 0.2480878472897761, 0.2931125046851219, 0.1908821715640061, 0.38588037472734515, 0.3105770892263204, 0.14520177234300785, 0.6563308710709123, 0.2381601249475682, 0.11618405467308678, 0.19059395954325628, 0.18889329628636692, 0.34134100427132447, 0.24771466473918285, 0.5251927634785839, 0.32203993143496074, 0.1768137778659343, 0.4375482762886494]

FEATURE_COUNT = 25


def med(a):
    s = sorted(a)
    m = len(s)
    return s[m // 2] if m % 2 else (s[m // 2 - 1] + s[m // 2]) / 2


def slope(arr, x0=0):
    n = len(arr)
    mean_y = sum(arr) / n
    mx = x0 + (n - 1) / 2
    num = 0.0
    den = 0.0
    for i, y in enumerate(arr):
        x = x0 + i
        num += (x - mx) * (y - mean_y)
        den += (x - mx) ** 2
    return num / max(den, 1)


def platform_norm(games):
    n = len(games[0]["daily_visits"]) if games else 14
    sums = [0.0] * n
    for g in games:
        dv = g["daily_visits"]
        for i in range(min(n, len(dv))):
            sums[i] += dv[i]
    m = sum(sums) / n or 1.0
    return [max(x / m, 0.15) for x in sums]


def features(g, pr, pn):
    dv0 = g["daily_visits"]
    v = g["visits"]
    dv = [x / pn[i] for i, x in enumerate(dv0)]
    active = [i for i, x in enumerate(dv0) if x > 0]
    ndata = len(active)
    l3 = [x for x in dv0[-3:] if x > 0]
    last3m = sum(l3) / max(len(l3), 1)
    r5 = med(dv[-5:]) if ndata > 4 else last3m
    r10 = med(dv[-10:]) or 1
    logdv = [math.log1p(x) for x in dv]
    lslope = slope(logdv)
    lslope8 = slope(logdv[-8:], len(logdv) - 8)
    peak = max(dv[-7:]) or 1
    decline = dv[-1] / peak
    spike = max(dv[-3:]) / r10
    grow = (r5 + 1) / (r10 + 1)
    rise = dv[-1] / (r5 + 1)
    fav_r = g["favorites"] / max(v, 1)
    sess = min(g["avg_session_min"], 45)
    new = 1 if ndata <= 4 else 0
    old = 1 - new
    return [
        1.0, new,
        math.log1p(r5) / 5 * old, math.log1p(r10) / 5 * old,
        lslope * old, lslope8 * old,
        min(decline, 2) / 2 * old, math.log(max(spike, 0.05)) / 3 * old,
        math.log1p(v) / 12 * old, min(fav_r * 20, 2) / 2 * old, sess / 45 * old,
        math.log1p(last3m) / 5 * new, lslope8 * new,
        min(decline, 2) / 2 * new, math.log(max(spike, 0.05)) / 3 * new,
        min(ndata, 4) / 4 * new, sess / 45 * new, min(fav_r * 20, 2) / 2 * new,
        math.log1p(v) / 12 * new,
        pr, pr * lslope * old, pr * math.log1p(last3m) / 5 * new,
        math.log1p(max(grow - 1, 0)) * old,
        math.log1p(g["favorites"]) / 8,
        math.log1p(max(rise - 1, 0)) * old,
    ]


def platform_ratio(games):
    n = min(len(g["daily_visits"]) for g in games)
    sums = [0.0] * n
    for g in games:
        dv = g["daily_visits"]
        for i in range(n):
            sums[i] += dv[i]
    first3 = sum(sums[:3]) / 3
    last3 = sum(sums[-3:]) / 3
    return last3 / max(first3, 1e-9)


def week_k(pr):
    if pr < 1.09:
        return 0
    if pr < 1.24:
        return 3
    if pr < 1.42:
        return 6
    return 10


def rank_board(snapshot):
    games = snapshot["games"]
    if not games:
        return []
    pr = platform_ratio(games)
    pn = platform_norm(games)
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        f = features(g, pr, pn)
        z = sum(w * ((x - mu) / sd) for w, x, mu, sd in zip(W[1:], f[1:], MU[1:], SD[1:]))
        z += W[0]
        scored.append((z, g["id"]))
    scored.sort(reverse=True)
    k = week_k(pr)
    return [gid for _, gid in scored[:k]]


def main():
    in_dir = os.environ.get("RADAR_INPUT_DIR", "/input")
    out_dir = os.environ.get("RADAR_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        path = os.path.join(in_dir, name)
        try:
            with open(path, "r", encoding="utf-8-sig") as fh:
                snapshot = json.load(fh)
            ranked = rank_board(snapshot)
        except Exception:
            ranked = []
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}))


if __name__ == "__main__":
    main()
