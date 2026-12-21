"""Learn conjunctions at the turn for a distal joint or a mirrored pair.

The counterfactuals are 2D stress tests, not examples of labelled human motion.
Only the numeric checks below run during tracking.
"""
from dataclasses import replace
from itertools import combinations
import math

import numpy as np

from motion_path import CHAINS


def _features(s, j):
    a,b,c = CHAINS[j]
    if s is None or not all(s.confidence[i] > 0 for i in (a,b,c)):
        return None
    u,v = s.xy[b]-s.xy[a], s.xy[c]-s.xy[b]
    if not (math.hypot(*u) >= .10 and math.hypot(*v) >= .10):
        return None
    bearing = math.degrees(math.atan2(u[0],u[1]))
    bend = math.degrees(math.atan2(abs(u[0]*v[1]-u[1]*v[0]), -u.dot(v)))
    if math.isfinite(bearing) and math.isfinite(bend):
        return dict(bend=bend,bearing=bearing)


def _delta(x, ref):
    return (x-ref+180.) % 360. - 180.


def check_turn(model, sample, side):
    values = {}
    for j,kind,target,tolerance in model.guards:
        if model.paired and (j%2 == 1) != (side=="left"):
            continue
        if j not in values:
            values[j] = _features(sample,j)
        if values[j] is None:
            return "GUARD_UNSEEN"
        if abs(_delta(values[j][kind],target)) > tolerance:
            return "GUARD_"+kind.upper()
    return ""


def _stats(clip, peak, j):
    rows = [(s.t,f) for s in clip if (f:=_features(s,j)) is not None]
    rest = [f["bend"] for t,f in rows if min(t-clip[0].t,clip[-1].t-t) <= .14]
    top = [f["bend"] for t,f in rows if abs(t-peak) <= .12]
    if len(rows) < .90*len(clip) or min(len(rest),len(top)) < 2:
        return None
    return np.median(rest),np.median(top),[f["bearing"] for _,f in rows]


def _fit(stats):
    """Learn a distinct target angle and/or a stable proximal direction."""
    if any(r is None for r in stats):
        return {}
    starts,peaks,angles = zip(*stats)
    a,b = np.median(starts),np.median(peaks)
    spread = max(abs(np.asarray(peaks)-b))
    swing = abs(b-a)
    out = {}
    # These margins are engineering priors in degrees, not population estimates.
    slack = max(18.,.25*swing,spread+10.)
    if slack < .5*swing and min((np.asarray(starts)-b)*np.sign(a-b)) > 2*slack:
        out["bend"] = (round(float(b),4),round(float(slack),4))
    values = np.concatenate(angles)
    center = _delta(values[0]+np.median(_delta(values,values[0])),0.)
    drift = np.quantile(abs(_delta(values,center)),.95)
    if drift <= 12.:
        out["bearing"] = (round(float(center),4),round(max(18.,float(drift)*2),4))
    return out


def _probe(clip,j,reflect):
    """Keep the tracked endpoint exactly fixed. Perturb only the latent joint."""
    a,b,c = CHAINS[j]
    for s in clip:
        xy = s.xy.copy()
        u,w = xy[b]-xy[a],xy[c]-xy[a]
        if reflect:
            # Reflection around root-to-tip preserves both lengths and included angle.
            if w.dot(w) > 1e-8:
                xy[b] = xy[a]+2*w*(u.dot(w)/w.dot(w))-u
        else:
            # A fixed shrink can make the distal segment impossibly long at rest.
            # Enforce ||w-k*u|| <= ||w-u|| and k <= 1 in a planar lift.
            if u.dot(u)>1e-8:
                minimum = 2*w.dot(u)/u.dot(u)-1
                xy[b] = xy[a]+min(1.,max(.35,minimum))*u
        yield replace(s,xy=xy)


def _count(model,clip):
    from exercises.learned import Counter
    counter = Counter(model)
    for s in clip:
        counter.update(s)
    return counter.count


def select_guards(model, cycles, folds):
    """Exact subset search with full FSM replay, including the empty set.

    Fit thresholds without the held cycle. Driver and checks were already
    selected on this lesson, so the scores measure internal consistency only.
    """
    ids = tuple(map(int,model.joints))
    if len(ids) != (2 if model.paired else 1) or not all(j in CHAINS for j in ids):
        return model, []
    stats = {j:[_stats(clip,t,j) for clip,t in cycles] for j in ids}
    def fit(skip):
        return {j:_fit([r for k,r in enumerate(stats[j]) if k!=skip]) for j in ids}
    full = fit(None)
    fitted = [fit(k) for k in range(len(folds))]
    kinds = sorted(set.intersection(*(set(f[j]) for f in [full,*fitted] for j in ids)))
    if not kinds:
        return model, []

    def guarded(base, params, subset):
        guards = tuple((j,kind,*params[j][kind]) for j in ids for kind in subset)
        return replace(base,guards=guards)

    trials = []
    for (fold,clip),params in zip(folds,fitted):
        base = replace(fold,driver=model.driver,checks=model.checks)
        probes = []
        for j in ids:
            for name in ("shorten","reflect"):
                altered = list(_probe(clip,j,name=="reflect"))
                # A degenerate projection must not earn a veto by disappearing.
                if any(_features(a,j) is not None and _features(b,j) is None
                       for a,b in zip(clip,altered)):
                    continue
                probes.append((name,altered))
        trials.append((base,clip,params,probes))
    rows = []
    for size in range(len(kinds)+1):
        for subset in combinations(kinds,size):
            held, misses = [], {"shorten":0,"reflect":0}
            for base,clip,params,probes in trials:
                candidate = guarded(base,params,subset)
                held.append(_count(candidate,clip))
                for name,altered in probes:
                    misses[name] += _count(candidate,altered)
            eligible = all(n==1 for n in held)
            if eligible and subset:
                final = guarded(model,full,subset)
                eligible = all(_count(final,clip)==1 for clip,_ in cycles)
            rows.append(dict(features=subset,held=held,false_events=misses,eligible=eligible))
    # Avoid adding a rule for a lesson that already fails a positive control.
    if not rows[0]["eligible"]:
        return model, rows
    winner = min((r for r in rows if r["eligible"]),
                 key=lambda r:(sum(r["false_events"].values()),len(r["features"])))
    return guarded(model,full,winner["features"]),rows
