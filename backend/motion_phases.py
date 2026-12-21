"""Phase-conditioned numeric checks for a single articulated chain or a mirrored pair.

No motion labels. Progress is measured by the selected driver, separately on
each side. Phase direction comes from the existing machine, never a future frame.
"""
from dataclasses import replace
from itertools import combinations
import math

import numpy as np

from motion_constraints import _features, _delta, _count, _fit, _stats
from motion_path import CHAINS


def _outside(rule,p,values):
    _,_,kind,center,slope,tol = rule
    return abs(_delta(values[kind],center+slope*(p-.5))) > tol


def _advance(since,t,bad,hold):
    # A single outlier cannot invalidate a repetition even at low frame rates.
    since = (t if since is None else since) if bad else None
    return since, since is not None and t-since >= hold


def _bracketed_time(points,tolerance):
    """Piecewise-linear duration above the bound at a sampled local peak.

    Only use completed triples. Both neighbours must support the same
    excursion outside the inner band, so an isolated spike cannot veto.
    """
    if len(points)!=3:
        return 0.
    (t0,a),(t1,b),(t2,c)=points
    if b<0:
        a,b,c=-a,-b,-c
    if not (tolerance/2<a<=tolerance<b and tolerance/2<c<=tolerance):
        return 0.
    return (b-tolerance)*((t1-t0)/(b-a)+(t2-t1)/(b-c))


class DirectionMonitor:
    """Local coordinates can hide a moving reference even before departure.
    Use only the proximal bearings _fit found stable across whole cycles.
    Timers are independent for both sides and never bridge missing data.
    """
    def __init__(self,model):
        self.rules=[(j,a,tol) for j,k,a,tol in model.guards if k=="bearing"]
        self.hold=model.limits.hold
        self.gap=min(.18,model.limits.gap)
        self.clear()

    def clear(self):
        self.starts={}
        self.recent={}
        self.last=None

    def update(self,s,t):
        if self.last is not None and t-self.last>self.gap:
            self.clear()
        self.last=t
        aligned,violation=True,False
        for j,a,tol in self.rules:
            f=_features(s,j)
            delta=_delta(f["bearing"],a) if f is not None else None
            outside=delta is not None and abs(delta)>tol
            self.starts[j],bad=_advance(self.starts.get(j),t,outside,self.hold)
            self.recent[j]=([] if delta is None else
                            self.recent.get(j,[])[-2:]+[(t,delta)])
            aligned=aligned and f is not None and not outside
            violation=violation or bad or _bracketed_time(self.recent[j],tol)>=self.hold
        return aligned,violation


class PhaseMonitor:
    def __init__(self,model,side):
        self.c = model.limits
        self.rules = {leg:tuple(r for r in model.phases if r[1]==leg and
                      (not model.paired or (r[0]%2==1)==(side=="left")))
                      for leg in ("out","back")}
        self.clear()

    def clear(self):
        self.since = {}
        self.last = self.leg = None
        self.observed = False

    def update(self,state,signal,t,sample):
        leg = "back" if state in ("TOP","LOWERING") else "out"
        if self.leg != leg or state=="COMPLETED":
            self.clear()
            self.leg = leg
        rules = self.rules[leg]
        if not rules or not signal.valid or state=="COMPLETED":
            self.since.clear()
            return ""
        c,p = self.c,signal.progress
        if not c.depart <= p <= c.turn_exit:
            self.since.clear()
            if (leg=="out" and p<=c.home) or (leg=="back" and p>=c.turn):
                self.observed = False
            if not self.observed and ((state=="RISING" and p>=c.turn)
                                      or (state=="LOWERING" and p<=c.home)):
                return "PHASE_UNSEEN"
            return ""
        values = _features(sample,rules[0][0])
        if values is None:
            self.since.clear()
            return ""
        self.observed = True
        if self.last is not None and t-self.last > min(.18,c.gap):
            self.since.clear()
        self.last = t
        for rule in rules:
            self.since[rule],bad = _advance(self.since.get(rule),t,_outside(rule,p,values),c.hold)
            if bad:
                return "PHASE_"+leg.upper()+"_"+rule[2].upper()
        return ""


def _tracks(model,cycles):
    from exercises.learned import Measure
    project = Measure(model)
    for clip,peak in cycles:
        rows = {(int(j),leg):[] for j in model.joints for leg in ("out","back")}
        for s in clip:
            m = project(s)
            for j,obs in zip(model.joints,(m.left,m.right)):
                if obs.progress is None:
                    continue
                leg = "out" if s.t<=peak else "back"
                rows[int(j),leg].append((s,obs.progress))
        yield rows


def _profile(tracks,j,leg,kind,c):
    # Each repetition gets one vote independent of its duration and sample rate.
    lines = []
    for track in tracks:
        band = [(p,_features(s,j)) for s,p in track[j,leg] if c.depart<=p<=c.turn_exit]
        clean = [(p,v[kind]) for p,v in band if v is not None]
        if len(clean)<max(3,.8*len(band)):
            return None
        x,y = np.array(clean).T
        if np.ptp(x)<.20:
            return None
        if kind=="bearing":
            y = y[0]+_delta(y,y[0])
        slope,center = np.polyfit(x-.5,y,1)
        lines.append((center,slope,x,y))
    centers,slopes = np.array([(l[0],l[1]) for l in lines]).T
    center = float(_delta(centers[0]+np.median(_delta(centers,centers[0])),0.))
    slope = float(np.median(slopes))
    if abs(slope)>360 or (kind=="bend" and center<0):
        return None
    worst = max(np.quantile(abs(_delta(y,center+slope*(x-.5))),.95) for _,_,x,y in lines)
    if worst>14.:
        return None
    return (j,leg,kind,round(center,4),round(slope,4),round(max(16.,2*float(worst)+5.),4))


def swivel(s,j,p,degrees):
    """Rotate the middle point about root-to-tip in 3D, then drop depth.

    Starting from a planar lift, both 3D segment lengths are preserved per
    frame. The endpoint and trunk do not change. No human validity label.
    """
    a,b,d = CHAINS[j]
    u,w = s.xy[b]-s.xy[a],s.xy[d]-s.xy[a]
    if not w.dot(w)>1e-6 or _features(s,j) is None:
        return s
    # Flat middle with smooth ramps. Keep rest and turn unchanged.
    z = min(1.,max(0.,(min(p,1-p)-.13)/.28))
    angle = math.radians(degrees)*z*z*(3-2*z)
    axial = w*(u.dot(w)/w.dot(w))
    xy = s.xy.copy()
    xy[b] = s.xy[a]+axial+math.cos(angle)*(u-axial)
    return replace(s,xy=xy)


def _hits(track,rules,c):
    """Score all single-feature vetoes in one pass. A subset veto is their union."""
    hit,since = set(),{}
    last = None
    for s,p in track:
        if not c.depart<=p<=c.turn_exit:
            since.clear()
            continue
        values = _features(s,rules[0][0])
        if values is None:
            # No reward for synthesizing an unobservable negative.
            return None
        if last is not None and s.t-last>min(.18,c.gap):
            since.clear()
        last = s.t
        for r in rules:
            since[r],bad = _advance(since.get(r),s.t,_outside(r,p,values),c.hold)
            if bad:
                hit.add(r[1:3])
    return hit


def _rank(keys,positives,negatives):
    # Exact search over <= 4 shared (leg,feature) keys. Avoid local greedy choices.
    options = []
    for n in range(len(keys)+1):
        for subset in combinations(sorted(keys),n):
            if any(bad.intersection(subset) for bad in positives):
                continue
            remaining = sum(not bad.intersection(subset) for bad in negatives)
            options.append((remaining,n,subset))
    return sorted(options)


def select_phases(model,cycles,folds):
    # No hidden-joint perturbation may move the driver, invalidate view
    # calibration or affect an endpoint constraint in the active window.
    if not model.guards or len(model.joints)!=(2 if model.paired else 1):
        return model,dict(status="not_applicable")
    ids = list(map(int,model.joints))
    def fit(base,tracks):
        family = {}
        for leg in ("out","back"):
            for kind in ("bearing","bend"):
                group = tuple(_profile(tracks,j,leg,kind,base.limits) for j in ids)
                if None not in group:
                    family[leg,kind] = group
        return family

    # Recompute projected progress with each fold's training path. The shared
    # segmentation and driver preselection still preclude an independent score.
    final_tracks = list(_tracks(model,cycles))
    full = fit(model,final_tracks)
    if not full:
        return model,dict(status="unstable")
    cases,keys = [],set(full)
    endpoints = {j:[_stats(clip,t,j) for clip,t in cycles] for j in ids}
    for i,(fold,clip) in enumerate(folds):
        params = {j:_fit(data[:i]+data[i+1:]) for j,data in endpoints.items()}
        guards = tuple((j,k,*params[j][k]) for j,k,_,_ in model.guards)
        base = replace(fold,driver=model.driver,checks=model.checks,guards=guards)
        tracks = list(_tracks(base,cycles))
        params = fit(base,tracks[:i]+tracks[i+1:])
        keys.intersection_update(params)
        cases.append((base,clip,tracks[i],params))
    if not keys:
        return model,dict(status="unstable")
    positives,negatives,probes = [],[],[]
    dropped = 0
    for base,clip,tracks,params in cases:
        for (j,leg),track in tracks.items():
            rules = [r for key in keys for r in params[key] if r[:2]==(j,leg)]
            if not rules:
                continue
            for angle in (0,20,95,145):
                altered = [(swivel(s,j,p,angle) if angle else s,p) for s,p in track]
                hit = _hits(altered,rules,base.limits)
                if hit is None:
                    dropped += 1
                    continue
                if angle<=20:
                    positives.append(hit)
                    continue
                # A weak perturbation within ordinary variation is ambiguous.
                shift = max((np.linalg.norm(a.xy[j-2]-b.xy[j-2])
                             for (a,p),(b,_) in zip(track,altered)
                             if base.limits.depart<=p<=base.limits.turn_exit),default=0.)
                if shift<.18:
                    dropped += 1
                    continue
                negatives.append(hit)
                probes.append((clip,altered))
    ranked = _rank(keys,positives,negatives)
    report = dict(status="no_gain",positive_controls=len(positives),discarded=dropped,
                  probes=len(negatives),subsets=2**len(keys),eligible=len(ranked),
                  selected=[],remaining=len(negatives))
    if not negatives:
        return model,report
    def attach(base,params,subset):
        return replace(base,phases=tuple(r for key in subset for r in params[key]))
    for missed,_,subset in ranked:
        if not subset:
            break
        winner = attach(model,full,subset)
        if not all(_count(attach(base,params,subset),clip)==1 and _count(winner,clip)==1
                   for base,clip,_,params in cases):
            continue
        # Never introduce a new failure on a sparse but countable positive.
        if any(_count(model,clip[::2])==1 and _count(winner,clip[::2])!=1
               for _,clip,_,_ in cases):
            continue
        # Confirm actual gain using the real FSM with all original checks enabled.
        before = after = 0
        for clip,altered in probes:
            by_time = {s.t:s for s,_ in altered}
            samples = [by_time.get(s.t,s) for s in clip]
            if _count(model,samples)==1:
                before += 1
                after += _count(winner,samples)
        if after<before:
            report.update(status="selected",selected=subset,remaining=missed,
                          replay_before=before,replay_after=after)
            return winner,report
    return model,report
