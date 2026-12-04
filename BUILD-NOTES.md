# Build spec — for the recorded build session

Entry for make.fun bounty u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.

Task: write main.py (Python 3.13, stdlib only, deterministic) that:
- reads every /input/<id>.in (JSON snapshot {"snapshot_date","games":[...]}) — support
  RADAR_INPUT_DIR / RADAR_OUTPUT_DIR env overrides for local testing
- writes /output/<id>.out: {"ranked": [...]} — at most 10 eligible game ids
  (visits < 25,000), likeliest to reach 100,000 visits within 30 days first;
  empty list when the week shows no breakout signature
- model: logistic regression, weights/mu/sd in model.json (25 features),
  standardize each feature (x-mu)/sd before dot with W
- feature spec (must match exactly, dv = daily_visits divided element-wise by
  the platform-normalized daily sum vector pn (each day's total across ALL
  games / mean, floored at 0.15)):
  0 bias 1.0; 1 new = 1 if active days (x>0) <= 4 else 0
  old regime (multiplied by (1-new)): log1p(r5)/5, log1p(r10)/5,
    lslope (slope of log1p(dv) over all days), lslope8 (slope over last 8 days,
    x0 = len-8), min(decline,2)/2 where decline = dv[-1]/max(dv[-7:]),
    log(max(spike,0.05))/3 where spike = max(dv[-3:])/r10,
    log1p(visits)/12, min(fav_ratio*20,2)/2, min(avg_session_min,45)/45
  new regime (multiplied by new): log1p(mean(active of last 3))/5, lslope8,
    min(decline,2)/2, log(max(spike,0.05))/3, min(active,4)/4, sess/45,
    fav_ratio*20 capped 2 /2, log1p(visits)/12
  shared: pr = platform ratio (sum of daily visits, last3 mean / first3 mean),
    pr*lslope*(1-new), pr*log1p(mean active last3)/5*new,
    log1p(max(grow-1,0))*(1-new) where grow = (r5+1)/(r10+1),
    log1p(favorites)/8, log1p(max(dv[-1]/(r5+1)-1,0))*(1-new)
- picks k by platform drift: pr<1.09 -> 0 (nothing broke out); pr<1.24 -> 3;
  pr<1.42 -> 6; else 10
- example snapshots may have 7 daily counts and no creator field: be robust
  (use dv[-1] not dv[13], generalized slope function)
- verify: run kit checker
  /root/workspace/radar/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-kit/examples/reference/checker/pack/main.ts
  on all 13 examples (ex1 must output exactly ["g114"]) — target: 10 of 13 pass
  (p01, p02 known hard: quiet weeks); two runs must produce identical bytes;
  full run < 1 second
- commit any changes to main.py (do NOT change model.json)
