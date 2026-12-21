"""Representation selection for guided lessons, independent of a shared body path.

All tests operate on the same untransformed observations. A coordinate change
only affects projection. A fifth repetition is never available in this module.
"""
from collections import Counter as Counts
from dataclasses import replace
from time import perf_counter

import numpy as np

from exercises.learned import Counter
from motion_constraints import _features, _fit, _stats, _count
from motion_fit import _build, _context, _prototype
from motion_joint import _trials, _replay_widths, variation_for_ids, WIDTHS
from motion_path import CHAINS, Limits, Template, reframe
from motion_phases import _tracks, _profile

BASES = ("body", "distal", "hinge", "angle")


def _eligible(ids,cycles):
    if len(cycles)!=4 or len(ids) not in (1,2) or not all(j in CHAINS for j in ids):
        return "unsupported_chain"
    if len(ids)==2 and not (ids[0]%2==1 and ids[1]==ids[0]+1):
        return "not_mirrored"
    for clip,_ in cycles:
        if any(s.pose_reason!="OK" or any(_features(s,j) is None for j in ids) for s in clip):
            return "incomplete_evidence"
    return ""


def _without(items,k):
    return items[:k]+items[k+1:]


def _parameters(ids,cycles):
    # No held repetition contributes to its fold's reference or thresholds.
    stats={j:[_stats(clip,t,j) for clip,t in cycles] for j in map(int,ids)}
    groups=[]
    for k in range(len(cycles)+1):
        params={j:_fit(_without(values,k)) for j,values in stats.items()}
        if not all("bearing" in p for p in params.values()):
            raise ValueError("近端方向不稳定，无法安全切换运动坐标")
        groups.append(params)
    return groups


def _paths(ids,cycles,basis,knots,params):
    converted=[([reframe(s,ids,basis) for s in clip],t) for clip,t in cycles]
    curves=[_prototype(ids,c,knots) for c in converted]
    checks=("path","middle")+(("sync",) if len(ids)==2 else ())
    paths=[]
    for k,group in enumerate(params):
        train=_without(converted,k)
        path=_build(ids,train,_without(curves,k),True)
        if path.paired!=(len(ids)==2):
            raise ValueError("左右轨迹不满足分侧要求")
        # Obtain progress from this chart; estimate phase guards in raw geometry.
        tracks=list(_tracks(path,train))
        for track,(clip,_) in zip(tracks,_without(cycles,k)):
            raw={s.t:s for s in clip}
            for key,rows in track.items():
                track[key]=[(raw[s.t],p) for s,p in rows]
        phases=tuple(_profile(tracks,j,leg,"bearing",path.limits)
                     for j in group for leg in ("out","back"))
        if None in phases:
            raise ValueError("去程或回程方向证据不足")
        guards=tuple((j,kind,*values) for j,p in group.items() for kind,values in p.items())
        paths.append(replace(path,basis=basis,checks=checks,guards=guards,phases=phases))
    return paths


def _rigid(clip,ids):
    """Match root-to-tip directions while holding each initial joint angle.

    A rotation in the image plane keeps both segment lengths fixed. Skip
    undefined directions instead of manufacturing an invisible negative.
    """
    result=[]
    for s in clip:
        xy=s.xy.copy()
        for j in ids:
            a,b,c=CHAINS[j]
            ref=clip[0].xy[[b,c]]-clip[0].xy[a]
            u,v=ref[1],s.xy[c]-s.xy[a]
            denom=np.linalg.norm(u)*np.linalg.norm(v)
            if denom<1e-8:
                return None
            cos,sin=u.dot(v)/denom,(u[0]*v[1]-u[1]*v[0])/denom
            xy[[b,c]]=xy[a]+ref@np.array([[cos,sin],[-sin,cos]])
        result.append(replace(s,xy=xy))
    return result


def _tests(ids,cycles,params):
    # _trials needs endpoints and reference direction. Use the individual
    # clip for constructing mutations, never require a pooled body model.
    tests=[]
    for k,(clip,turn) in enumerate(cycles):
        guards=tuple((j,"bearing",*p["bearing"]) for j,p in params[k].items())
        path=_prototype(ids,(clip,turn),9)
        ref=Template(ids,path,.105,Limits(),1,paired=len(ids)==2,guards=guards)
        if all("bend" in p for p in params[k].values()):
            rigid=_rigid(clip,ids)
            if rigid:
                tests.append((k,"rigid",0,rigid))
        for name,n,probe in _trials(ref,clip,turn):
            # A counterexample cannot earn credit by hiding its landmarks.
            if n==0 and any(_features(s,j) is None for s in probe for j in ids):
                continue
            tests.append((k,name,n,probe))
        tests.append((k,"truncated",0,[s for s in clip if s.t<=turn]))
        # Partial movement by one side must never become a full pair.
        if len(ids)==2:
            for j in ids:
                chain=list(CHAINS[j][1:])
                one=[]
                for s in clip:
                    xy=s.xy.copy()
                    xy[chain]=clip[0].xy[chain]
                    one.append(replace(s,xy=xy))
                tests.append((k,"one_side",0,one))
    families={name for _,name,n,_ in tests if not n}
    if not {"partial","jump","reflected","shortened","swing_out","swing_back"}<=families:
        raise ValueError("缺少有效的几何反例")
    return tests


def _variants(paths):
    # Mandatory path, middle passage, proximal direction and paired synchrony.
    # Compare an additional bend veto with the empty set. Width multipliers
    # are shared with the existing joint search. No per-person adjustments.
    for bend in (False,True):
        if not bend and paths[0].basis=="angle":
            continue
        if bend and any(not any(g[:2]==(j,"bend") for g in m.guards)
                        for m in paths for j in m.joints):
            continue
        group=[]
        for m in paths:
            guards=tuple(g for g in m.guards if bend or g[1]!="bend")
            group.append(Template.parse(replace(m,guards=guards).export()))
        yield ["bend"] if bend else [],group


def _quality(errors,tests):
    total=Counts(t[1] for t in tests)
    failed=Counts(tests[i][1] for i in errors)
    return (max((n/total[k] for k,n in failed.items()),default=0.),len(errors))


def _evaluate(paths,tests):
    # One projection per chart and sample. The optional bend veto and widths
    # only affect the original FSM, so identical off-path flags can share work.
    from exercises.learned import Measure
    variants=list(_variants(paths))
    if not variants:
        return
    rows=[[dict(basis=paths[0].basis,extra=extra,width=w,held=[],miss=[],veto=None)
           for w in WIDTHS] for extra,group in variants]
    project=[Measure(m) for m in variants[0][1][:-1]]
    order=sorted(range(len(tests)),key=lambda i: (tests[i][1]!="observed",tests[i][2]))
    for index in order:
        k,name,n,clip=tests[index]
        stream=None
        for (_,group),family in zip(variants,rows):
            if name!="observed" and all(row["veto"] for row in family):
                continue
            if stream is None:
                stream=[project[k](s) for s in clip]
            for count,row in zip(_replay_widths(group[k],clip,stream),family):
                if name=="observed":
                    row["held"].append(count)
                    if count!=1:
                        row["veto"]="held"
                elif not row["veto"] and count!=n:
                    if n==0 or count>1:
                        row["veto"]=name
                    else:
                        row["miss"].append(index)
    for (_,group),family in zip(variants,rows):
        for row in family:
            m=group[-1]
            radius=m.radius*row["width"]
            if radius>5:
                continue
            row["score"]=_quality(row["miss"],tests) if not row["veto"] else None
            yield row,replace(m,radius=radius),group[:-1]


def _disagreement(tied,tests):
    # A prediction split is a reason to ask, never evidence of user intent.
    # Do not weight a hypothesis more merely because duplicate widths survived.
    if not tied:
        return None
    signatures={tuple(row["miss"]) for row,_,_ in tied}
    best=None
    for name in ("translate","rotate"):
        for i,(k,family,_,_) in enumerate(tests):
            if name!=family:
                continue
            rejects=sum(i in v for v in signatures)
            split=min(rejects,len(signatures)-rejects)
            if split and (not best or split>best["split"]):
                best=dict(change=name,split=split,support=len(signatures)-rejects,
                          opposed=rejects,hypotheses=len(signatures))
    return best


def _consensus(tied,tests,errors):
    result={"tolerated":[],"rejected":[],"uncertain":[]}
    for name in ("translate","rotate","partial","jump","deform","rigid","reflected",
                 "shortened","swing_out","swing_back","out","back","truncated"):
        indexes={i for i,t in enumerate(tests) if t[1]==name}
        agreed=(len({tests[i][0] for i in indexes})>=3 and not indexes.intersection(errors)
                and all(not indexes.intersection(row["miss"]) for row,_,_ in tied))
        kind="tolerated" if name in ("translate","rotate") else "rejected"
        result[kind if agreed else "uncertain"].append(name)
    return result


def _pool(ids,cycles,knots,report):
    reason=_eligible(ids,cycles)
    if reason:
        report["skip"]=reason
        return [],[]
    try:
        params=_parameters(ids,cycles)
        tests=_tests(ids,cycles,params)
    except ValueError as exc:
        report["skip"]=str(exc)
        return [],[]
    observed=variation_for_ids(ids,cycles)
    excluded={"distal":{"rotate"},"hinge":{"translate"},"body":{"translate","rotate"}}
    unknown=excluded.get(observed.get("basis"),set())
    tests=[t for t in tests if t[1] not in unknown]
    report.update(observed=observed,unlabelled=sorted(unknown),
                  probes=dict(Counts(name for _,name,_,_ in tests)))
    pool=[]
    for basis in BASES:
        try:
            paths=_paths(ids,cycles,basis,knots,params)
            for row,model,folds in _evaluate(paths,tests):
                report["rows"].append(row)
                if not row["veto"]:
                    pool.append((row,model,folds))
        except ValueError as exc:
            report["excluded"][basis]=str(exc)
    return pool,tests


def _errors(model,tests):
    return {i for i,(_,_,n,x) in enumerate(tests) if _count(model,x)!=n}


def _continuous(model,cycles,samples):
    counter=Counter(model)
    peaks=[]
    for s in samples:
        event=counter.update(s)
        if event["event"]:
            peaks.append(event["event_top"])
    return (counter.count==len(peaks)==len(cycles) and
            all(clip[0].t<=t<=clip[-1].t for t,(clip,_) in zip(peaks,cycles)))


def _pick(pool,tests,baseline,cycles,samples,signs,report):
    if not pool:
        return None
    preferred=report["observed"].get("basis")
    def rank(item):
        row,model,_=item
        return (row["score"],len(row["extra"]),model.basis!=preferred,
                row["width"],BASES.index(model.basis))
    pool=sorted(pool,key=rank)
    best=pool[0][0]["score"]
    tied=[p for p in pool if p[0]["score"]==best]
    report.update(ties=len(tied),bases=sorted({m.basis for _,m,_ in tied}),
                  query=_disagreement(tied,tests))
    old=_errors(baseline,tests) if baseline is not None else None
    if old is not None:
        report["control_errors"]=len(old)
        report["control_missed"]=[tests[i][1] for i in sorted(old)]
        if not old:
            return None
    # Require a strict gain over a viable incumbent on the same trial indices.
    for row,m,folds in pool:
        m=_context(m,m.joints,cycles,samples,signs,m.limits.turn)
        model=Template.parse(m.export())
        if not _continuous(model,cycles,samples):
            row["veto"]="continuous"
            continue
        wrong=set()
        for i,(_,name,n,x) in enumerate(tests):
            count=_count(model,x)
            if count==n:
                continue
            if not n or name=="observed" or count>1:
                row["veto"]="compiled_replay"
                break
            wrong.add(i)
            if old is not None and (i not in old or wrong==old):
                row["veto"]="no_strict_gain"
                break
        if row["veto"]:
            continue
        row["final_errors"]=len(wrong)
        # Verify the projected-stream shortcut with the full, serialized
        # counters. The strongest score must be reproducible, even after rounding.
        checked=[Template.parse(replace(f,radius=f.radius*row["width"]).export()) for f in folds]
        if any(_count(checked[k],x)!= (0 if i in row["miss"] else n)
               for i,(k,_,n,x) in enumerate(tests)):
            row["veto"]="fold_replay"
            continue
        peers=[p for p in pool if p[0]["score"]==row["score"] and not p[0]["veto"]]
        report.update(ties=len(peers),bases=sorted({p[1].basis for p in peers}))
        report["evidence"]=_consensus(peers,tests,wrong)
        report["query"]=_disagreement(peers,tests)
        report["chosen"]=dict(basis=model.basis,extra=row["extra"],width=row["width"],
                              held=row["held"],missed=[tests[i][1] for i in row["miss"]],
                              final_missed=[tests[i][1] for i in sorted(wrong)])
        return model
    return None


def compare(ids,cycles,samples,knots,signs,started,classic):
    report=dict(status="evaluating",rows=[],excluded={})
    pool,tests=_pool(ids,cycles,knots,report)
    prepared=perf_counter()
    try:
        old,stats=classic()
    except ValueError as exc:
        exc.early=report
        if not pool:
            report["status"]="unavailable"
            raise
        old=None
        report["control_failure"]=str(exc)
    chosen=_pick(pool,tests,old,cycles,samples,signs,report)
    now=perf_counter()
    report.update(search_ms=round((prepared-started)*1000,1),
                  total_ms=round((now-started)*1000,1))
    if chosen is None:
        if old is None:
            report["status"]="veto"
            error=ValueError("候选未通过连续回放或反例复核。"+report["control_failure"])
            error.early=report
            raise error
        report["status"]="retained" if "skip" not in report else "skipped"
        stats["early"]=report
        return old,stats
    report["status"]="selected"
    row=report["chosen"]
    tick=perf_counter()
    chosen=Template.parse(chosen.export())
    timing=dict(identify=report["search_ms"],validate=round((now-prepared)*1000,1),
                export_check=round(1000*(perf_counter()-tick),3))
    return chosen,dict(cycles=len(cycles),held=row["held"],joints=ids.tolist(),skipped=0,
        early=report,guard_trials=[],phase_report={"status":"early"},
        joint_report=dict(status="selected",stage="early",ties=report["ties"],bases=report["bases"],
                          evidence=report["evidence"],observed_variation=report["observed"],
                          chosen=dict(basis=chosen.basis,
                          radius=chosen.radius,driver=None,regressions=0 if old else None),
                          candidates=len(report["rows"]),ms=report["total_ms"]),
        timing_ms=timing,radius=round(chosen.radius,4),knots=knots,paired=chosen.paired,
        checks=chosen.checks,driver=chosen.driver,ranking=[dict(failed=row["missed"]+row["final_missed"],
        held=row["held"],checks=chosen.checks,driver=None)],original_turn=chosen.limits.turn,
        sustained=[],turn=chosen.limits.turn)
