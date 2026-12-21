"""Search a deliberately small rule family. Every evaluation reuses the real SETS FSM."""
from dataclasses import replace
from itertools import combinations

import numpy as np

from motion_path import OPTIONS
from exercises.learned import Counter, Measure


def drivers(folds):
    """Eligible single coordinates must move on both sides and be mostly monotone."""
    yield None
    paths = np.stack([f.path for f,_ in folds])
    step = 2 if folds[0][0].paired else 1
    for row in range(paths.shape[2]//step):
        for axis in (0,1):
            track = paths[:,:,row*step:row*step+step,axis]
            delta = track[:,-1]-track[:,0]
            if np.min(abs(delta)) < .25:
                continue
            p = (track-track[:,0:1])/delta[:,None]
            if np.min(np.diff(p,axis=1)) >= -.045:
                yield row,axis


def probes(model, clip):
    """Contract assumptions, not observed labels. Do not use the evaluation fixtures."""
    ids = model.joints
    t = np.array([s.t for s in clip])
    top = model.path[-1]
    base = model.path[0]
    d = top-base
    sideways = np.stack([-d[:,1],d[:,0]],axis=1)
    sideways *= .38 / np.maximum(np.linalg.norm(sideways,axis=1,keepdims=True),.05)
    # On a symmetric movement a common rotation of both displacement vectors
    # produces asymmetric phases, so sync alone can reject the wrong path.
    # Also probe mirrored arcs that preserve both endpoint times and symmetry.
    # A negative probe has to extend beyond this fold's measured noise envelope.
    symmetric = sideways*max(1.,1.8*model.radius/.38)
    if model.paired:
        symmetric[1::2] *= -1
    variants = ["partial","jump","deform"]
    if model.paired:
        variants.extend(["arc_in","arc_out"])
    for name in variants:
        out = []
        for s in clip:
            xy = s.xy.copy()
            if name == "partial":
                xy[ids] = base+(xy[ids]-base)*.48
            elif name == "jump":
                xy[ids] = top if .27 < (s.t-t[0])/(t[-1]-t[0]) < .73 else base
            else:
                u = np.clip(((xy[ids]-base)*d).sum()/np.sum(d*d),0.,1.)
                offset = sideways if name=="deform" else symmetric*(1 if name=="arc_in" else -1)
                xy[ids] += offset*4*u*(1-u)
            out.append(replace(s,xy=xy))
        yield name,0,out
    if not model.paired:
        return
    # Delay a complete side beyond the template's synchrony policy. Pad the recording.
    dt = float(np.median(np.diff(t)))
    delay = max(1, min(len(clip),round(.65/max(dt,.005))))
    later = []
    for i in range(len(clip)+delay):
        s = clip[min(i,len(clip)-1)]
        xy = s.xy.copy()
        xy[ids[1::2]] = clip[max(i-delay,0)].xy[ids[1::2]]
        later.append(replace(s,t=t[0]+i*dt,xy=xy))
    yield "late",0,later
    # A missing joint need not cancel a repetition when both sides still carry evidence.
    energy = (d*d).sum(axis=1)
    for j in range(0,len(ids),2):
        if (energy[j]/energy.sum() > 1-model.limits.support
                or energy[j]/energy[::2].sum() > .84):
            continue
        out = []
        for s in clip:
            xy,conf = s.xy.copy(),s.confidence.copy()
            xy[ids[j]],conf[ids[j]] = np.nan,0.
            out.append(replace(s,xy=xy,confidence=conf))
        yield "masked_"+str(ids[j]),1,out


def evaluate(model, stream):
    counter = Counter(model)
    for m in stream:
        counter.consume(m)
    return counter.count


def select(model, folds):
    """Minimize errors first, then number of checks and coordinate cost.
    Cycles and visible joints are already selected, so this is internal model selection.
    """
    # Cache feature calculations. The holdout fold always uses its own remaining exemplars.
    trials = [("held",1,f,clip) for f,clip in folds]
    f,clip = folds[len(folds)//2]
    trials.extend((name,n,f,c) for name,n,c in probes(f,clip))
    cache = []
    for name,n,f,clip in trials:
        project = Measure(f)
        cache.append((name,n,f,clip,project,[project(s) for s in clip]))
    options = OPTIONS if model.paired else OPTIONS[:-1]
    rows = []
    for driver in drivers(folds):
        streams = []
        for name,n,f,clip,project,obs in cache:
            dense = [project.scalar(s,m,driver) for s,m in zip(clip,obs)] if driver else obs
            sparse = dense
            if driver is not None:
                single = Measure(replace(f,driver=driver,checks=()))
                sparse = [single(s) for s in clip]
            streams.append((name,n,f,dense,sparse))
        for k in range(len(options)+1):
            for checks in combinations(options,k):
                wrong,held = [],[]
                for name,n,f,dense,sparse in streams:
                    pick = replace(f,driver=driver,checks=checks)
                    result = evaluate(pick,dense if "path" in checks else sparse)
                    if name=="held":
                        held.append(result)
                    if result!=n:
                        wrong.append(name)
                cost = (len(wrong),k,int(driver is None or "path" in checks),int(driver is None))
                rows.append(dict(cost=cost,driver=driver,checks=checks,failed=wrong,held=held))
    rows.sort(key=lambda r:r['cost'])
    best = rows[0]
    if best["held"].count(1) < .8*len(folds):
        raise ValueError("留出回放无法稳定重现示范，请重新示范")
    winner = replace(model,checks=best["checks"],driver=best["driver"])
    return winner,rows
