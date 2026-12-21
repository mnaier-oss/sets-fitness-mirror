"""Joint, finite search of coordinate frame, progress driver and path budget.

A lesson alone cannot specify which deviations the author considers legitimate.
Keep measured demonstrations, explicit invariance assumptions and veto probes
separate. Do not learn from prior predictions or from external recordings.
"""
from collections import Counter as Counts
from dataclasses import replace
from itertools import groupby
from math import cos, sin, radians, sqrt

import numpy as np

from exercises.learned import Counter, Measure
from motion_constraints import _count, _delta, _features, _fit, _probe, _stats
from motion_path import Template, CHAINS, reframe
from motion_phases import _profile, _tracks, swivel
from motion_selection import drivers, probes


BASES = ("body", "distal", "hinge")
WIDTHS = (1.,sqrt(2.),2.)


def _rotate(clip,ids,angle,rigid):
    """Rotate proximal segments, either translating or co-rotating distal ones."""
    for s in clip:
        xy = s.xy.copy()
        for j in ids:
            root,mid,tip = CHAINS[j]
            a = radians(angle(s) if callable(angle) else angle[j])
            rot = np.array([[cos(a),-sin(a)],[sin(a),cos(a)]])
            if j%2==0:
                rot = rot.T
            u,v = xy[mid]-xy[root],xy[tip]-xy[mid]
            xy[mid] = xy[root]+rot@u
            xy[tip] = xy[mid]+(rot@v if rigid else v)
        yield replace(s,xy=xy)


def _trials(base,clip,turn):
    """Use exactly the same raw trajectories for competing representations."""
    yield "observed",1,clip
    yield "sparse",1,clip[::2]
    yield "sparse",1,clip[1::2]
    yield from probes(base,clip)
    # Use the demonstrated chain and the conservative interior of the existing
    # directional allowance. These are assumptions, never human ground truth.
    degrees = min([g[3] for g in base.guards if g[1]=="bearing"]+
                  [r[5] for r in base.phases if r[2]=="bearing"])
    # Recenter each demonstration before sampling the allowed band. Simply
    # adding a fixed displacement can push an already offset cycle past a veto.
    deviations = {}
    for j,kind,center,_ in base.guards:
        if kind=="bearing":
            departures = [_delta(_features(s,j)["bearing"],center) for s in clip]
            deviations[j] = np.median(departures)*(1 if j%2 else -1)
    for sign in (-1,1):
        offset = {j:sign*degrees*2/3+d for j,d in deviations.items()}
        for rigid,name in ((False,"translate"),(True,"rotate")):
            yield name,1,list(_rotate(clip,base.joints,offset,rigid))
    # Hinge coordinates erase a rigid rotation, including a large transient
    # substitution. Challenge the raw direction checks on BOTH legs.
    for leg in ("out","back"):
        a,b = (clip[0].t,turn) if leg=="out" else (turn,clip[-1].t)
        def angle(s):
            if not a<s.t<b:
                return 0.
            return 2*degrees*sin(np.pi*(s.t-a)/(b-a))**2
        yield "swing_"+leg,0,list(_rotate(clip,base.joints,angle,True))
    for j in base.joints:
        for flip in (True,False):
            data = list(_probe(clip,j,flip))
            if all(_features(b,j) is not None for b in data):
                yield ("reflected" if flip else "shortened"),0,data
        for out in (True,False):
            data = []
            for s in clip:
                q = ((s.t-clip[0].t)/(turn-clip[0].t) if s.t<=turn else
                     (clip[-1].t-s.t)/(clip[-1].t-turn))
                data.append(swivel(s,j,q,125.) if (s.t<=turn)==out else s)
            if all(_features(b,j) is not None for b in data):
                yield ("out" if out else "back"),0,data


def _geometry(model,cycles,folds,basis):
    """Fit a path in the proposed coordinates, excluding each held cycle."""
    from motion_fit import _prototype,_build
    ids = model.joints
    if basis=="body":
        return [f for f,_ in folds]+[model]
    converted = [([reframe(s,ids,basis) for s in clip],peak) for clip,peak in cycles]
    curves = [_prototype(ids,cycle,len(model.path)) for cycle in converted]
    result = []
    for i in range(len(cycles)+1):
        train = converted[:i]+converted[i+1:]
        geom = _build(ids,train,curves[:i]+curves[i+1:],model.paired)
        if geom.paired!=model.paired:
            raise ValueError("左右两侧的局部运动不一致")
        result.append(geom)
    return result


def _attach(model,geom,basis,driver,train,full):
    # Retain the temporal and geometric safety requirements. Refit each
    # progress-dependent phase in its own coordinate frame and fold.
    if full:
        guards = model.guards
    else:
        params = {j:_fit([_stats(clip,t,j) for clip,t in train]) for j in model.joints}
        guards = tuple((j,k,*params[j][k]) for j,k,_,_ in model.guards)
    checks = model.checks if "path" in model.checks else ("path",*model.checks)
    candidate = replace(geom,checks=checks,driver=driver,basis=basis,
                        guards=guards,phases=model.phases)
    if full:
        candidate = replace(candidate,trunk=model.trunk,rectify=model.rectify,
                            facing=model.facing,axis=model.axis,axis_turn=model.axis_turn,
                            anchors=model.anchors)
    tracks = list(_tracks(candidate,train))
    phases = tuple(_profile(tracks,j,leg,kind,candidate.limits)
                   for j,leg,kind,*_ in model.phases)
    if None in phases:
        return None
    return replace(candidate,phases=phases)


def _families(model,cycles,folds):
    for basis in BASES:
        try:
            paths = _geometry(model,cycles,folds,basis)
        except ValueError:
            continue
        choices = list(drivers([(p,None) for p in paths]))
        for driver in choices:
            models = [_attach(model,g,basis,driver,cycles[:i]+cycles[i+1:],i==len(cycles))
                      for i,g in enumerate(paths)]
            if None not in models:
                yield basis,driver,models


def _streams(models,clip):
    """Shared projection for all scalar charts of the same path."""
    first = models[0]
    projected = Measure(replace(first,driver=None,basis="body"))
    reference = [reframe(s,first.joints,first.basis) for s in clip]
    path = [projected(s) for s in reference]
    for model in models:
        if model.driver is None:
            yield path
        else:
            yield [projected.scalar(s,m,model.driver) for s,m in zip(reference,path)]


def _replay_widths(base,clip,stream):
    # Uncalibrated held folds only. View discontinuities are filtered before
    # the search. For a fixed stream the radius enters the FSM solely via
    # the off-path flags. Identical flag sequences have identical counts.
    residuals = []
    for m in stream:
        a,b=m.left,m.right
        if a.progress is None or b.progress is None or m.support<base.limits.support:
            residuals.append((0.,1.))
        else:
            err=sqrt((a.error**2+b.error**2)/2)
            residuals.append((err,sqrt(2.) if min(a.progress,b.progress)>=base.limits.turn else 1.))
    cache = {}
    for width in WIDTHS:
        radius = base.radius*width
        flags = tuple(r>radius*factor for r,factor in residuals)
        if flags not in cache:
            c = Counter(replace(base,radius=radius))
            for s,m in zip(clip,stream):
                c.consume(m,sample=s)
            cache[flags] = c.count
        yield cache[flags]


def _observed_variation(model,cycles):
    """Is there a repeatable nuisance transformation in the actual lesson?

    Compare a held repetition to the other repetitions at the same landmarks
    (rest, turn, return) in three frames. Ignore tiny differences, unstable
    reference points and a single influential cycle. No synthetic data here.
    """
    return variation_for_ids(model.joints,cycles)


def variation_for_ids(ids,cycles):
    """Compare like units. A unit-angle chart cannot compete in shoulder widths."""
    if len(cycles)<4:
        return dict(status="few_cycles")
    scores={}
    for basis in BASES:
        marks,noise=[],[]
        for clip,t in cycles:
            points=[]
            for time in (clip[0].t,t,clip[-1].t):
                window=[reframe(s,ids,basis).xy[ids] for s in clip if abs(s.t-time)<=.12]
                if len(window)<2:
                    return dict(status="sparse")
                center=np.median(window,axis=0)
                points.append(center)
                noise.append(np.median(np.linalg.norm(window-center,axis=-1)))
            marks.append(points)
        marks=np.asarray(marks)
        diffs=[]
        for i,curve in enumerate(marks):
            ref=np.median(np.delete(marks,i,axis=0),axis=0)
            diffs.append(float(np.sqrt(np.mean(np.sum((curve-ref)**2,axis=-1)))))
        scores[basis]=dict(error=float(np.median(diffs)),jitter=float(np.median(noise)),folds=diffs)
    first,second,*_ = sorted(BASES,key=lambda b:scores[b]["error"])
    best,alt=scores[first],scores[second]
    floor=max(.025,3*max(best["jitter"],alt["jitter"]))
    wins=sum(a+floor<b for a,b in zip(best["folds"],alt["folds"]))
    supported=alt["error"]>2*best["error"] and wins>=.75*len(cycles)
    return dict(status="supported" if supported else "ambiguous",
                basis=first if supported else None,wins=wins,cycles=len(cycles),
                error={k:round(v["error"],5) for k,v in scores.items()},floor=round(floor,5))


def _rank(rows,baseline,tests,preferred=None):
    """Never trade a baseline success for gains on another example.
    Minimize worst-family error first. Retain ties for the dependency report.
    """
    names = [name for _,name,_,_ in tests]
    totals = Counts(names)
    for row in rows:
        wrong = row["errors"]
        row["regressions"] = len(wrong-baseline["errors"])
        failed = Counts(names[i] for i in wrong)
        row["failures"] = dict(failed)
        row["score"] = (max((n/totals[k] for k,n in failed.items()),default=0.),len(wrong))
    safe = [row for row in rows if not row["regressions"]]
    best = min(r["score"] for r in safe)
    tied = [r for r in safe if r["score"]==best]
    # No positive evidence of a change -> prefer the unmodified template.
    tied.sort(key=lambda r:(r is not baseline,r["basis"]!=preferred,r["width"] or float("inf"),BASES.index(r["basis"]),
                            r["driver"] is None,str(r["driver"])))
    return tied


def _admissible(model,cycles):
    if not model.phases or model.basis!="body":
        return "no_phase_path"
    if any(not any(g[:2]==(j,"bearing") for g in model.guards) or
           not all(any(r[:3]==(j,leg,"bearing") for r in model.phases)
                   for leg in ("out","back")) for j in model.joints):
        return "direction_unprotected"
    if any(s.pose_reason!="OK" or any(_features(s,j) is None for j in model.joints)
           for clip,_ in cycles for s in clip):
        return "incomplete_evidence"
    return ""


def _summary(row):
    return dict(basis=row["basis"],driver=row["driver"],width=round(row["width"],4) if row["width"] else None,
                radius=row["template"].radius if row["width"] else None,failures=row["failures"],
                regressions=row["regressions"])


def _evidence(tied,tests,counts):
    """Describe what the equally good alternatives actually agree on.
    Missing probes and inconsistent outcomes must not imply invariance.
    """
    evidence = {"tolerated":[],"rejected":[],"uncertain":[]}
    for family,expected in (("translate",1),("rotate",1),("partial",0),("jump",0),
                            ("deform",0),("swing_out",0),("swing_back",0),
                            ("reflected",0),("shortened",0),("out",0),("back",0)):
        idx = {i for i,(_,name,_,_) in enumerate(tests) if name==family}
        ok = (len({tests[i][0] for i in idx})>=3 and all(counts[i]==expected for i in idx)
              and not any(idx & r["errors"] for r in tied))
        evidence[("tolerated" if expected else "rejected") if ok else "uncertain"].append(family)
    return evidence


def search(model,cycles,folds,samples):
    reason = _admissible(model,cycles)
    if reason:
        return model,dict(status=reason)
    families = list(_families(model,cycles,folds))
    ref = next((ms for b,d,ms in families if b=="body" and d==model.driver),None)
    if ref is None:
        return model,dict(status="unstable_baseline")
    variation = _observed_variation(model,cycles)
    # A rotation and a shift of the joint origin are different hypotheses.
    # When one explains observed variation, the other has no assigned label.
    # Otherwise the default synthetic priors remain explicit in the report.
    excluded = {"distal":{"rotate"},"hinge":{"translate"},"body":{"rotate","translate"}}
    uncertain = excluded.get(variation.get("basis"),set())
    tests = [(k,name,n,trial) for k,(clip,turn) in enumerate(cycles)
             for name,n,trial in _trials(ref[k],clip,turn) if name not in uncertain]
    rows=[]
    for basis,group in groupby(families,key=lambda f:f[0]):
        variants = [ms for _,_,ms in group if all(m.radius*max(WIDTHS)<=5 for m in ms)]
        if not variants:
            continue
        failures = [[set() for _ in WIDTHS] for ms in variants]
        for idx,(k,name,expected,trial) in enumerate(tests):
            models = [ms[k] for ms in variants]
            for m,errors,stream in zip(models,failures,_streams(models,trial)):
                for bad,count in zip(errors,_replay_widths(m,trial,stream)):
                    if count!=expected:
                        bad.add(idx)
        for ms,errors in zip(variants,failures):
            if basis=="body":
                # Posture variation can make the old selector drop the path.
                # Keep that solution in competition while reopening path
                # checks for every other representation.
                unbounded=[replace(m,checks=tuple(q for q in m.checks if q!="path")) for m in ms]
                wrong={i for i,(k,_,n,trial) in enumerate(tests) if _count(unbounded[k],trial)!=n}
                rows.append(dict(basis=basis,driver=ms[-1].driver,width=0.,errors=wrong,
                                 template=Template.parse(unbounded[-1].export())))
            for width,bad in zip(WIDTHS,errors):
                obj=replace(ms[-1],radius=ms[-1].radius*width)
                rows.append(dict(basis=basis,driver=obj.driver,width=width,errors=bad,
                                 template=Template.parse(obj.export())))
    base = next((r for r in rows if r["basis"]=="body" and r["driver"]==model.driver
                 and r["width"]==(1. if "path" in model.checks else 0.)),None)
    if base is None:
        return model,dict(status="unstable_baseline")
    tied = _rank(rows,base,tests,variation.get("basis"))
    report = dict(status="no_gain",trials=dict(Counts(q[1] for q in tests)),
                  candidates=len(rows),safe=sum(not r["regressions"] for r in rows),
                  ties=len(tied),bases=sorted({r["basis"] for r in tied}),
                  drivers=sorted({str(r["driver"]) for r in tied}),
                  observed_variation=variation,unlabelled=sorted(uncertain),
                  baseline=_summary(base),ranking=[_summary(r) for r in rows])
    if tied[0]["score"]>=base["score"] or any(
            tests[i][1]=="observed" for i in tied[0]["errors"]):
        return model,report

    # Independent of the cached search: include normalization, view protection,
    # calibration, JSON rounding and the complete continuous recording order.
    expected = [n for _,_,n,_ in tests]
    old = [_count(model,trial) for _,_,_,trial in tests]
    if _count(model,samples)!=len(cycles):
        return model,dict(report,status="baseline_sequence_mismatch")
    for winner in tied:
        if not winner["width"]:
            continue  # removal of path protection is diagnostic only
        candidate=winner["template"]
        if _count(candidate,samples)!=len(cycles):
            continue
        new=[_count(candidate,trial) for _,_,_,trial in tests]
        if any((n==0 or a==n or test[1]=="observed") and b!=n
               for a,b,n,test in zip(old,new,expected,tests)):
            continue
        gains = Counts(tests[i][1] for i,(a,b,n) in enumerate(zip(old,new,expected))
                       if b==n and a!=n)
        if not gains:
            continue
        report.update(status="selected",chosen=_summary(winner),gains=dict(gains),
                      evidence=_evidence(tied,tests,new))
        return candidate,report
    report["status"]="replay_veto"
    return model,report
