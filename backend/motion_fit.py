"""Learn a reversible path from repeated unlabeled excursions. NumPy only."""
from dataclasses import replace
from time import perf_counter
import numpy as np

from exercises.learned import Counter, Measure
from motion_path import Limits, Projector, Template, paired_path, view_terms


def _find_cycles(samples):
    if len(samples) < 24:
        raise ValueError("示范太短，请保持起势一秒，连续做 4 至 6 次完整往返")
    t = np.array([s.t for s in samples])
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("示范帧时间须严格递增")
    xyz = np.stack([s.xy for s in samples])
    seen = np.isfinite(xyz).all(axis=2)
    if len({s.subject for s, ok in zip(samples, seen.any(axis=1)) if ok}) > 1:
        raise ValueError("示范期间主体切换，请保持在画面内")
    valid = np.flatnonzero(seen.any(axis=1))
    if len(valid) < .80 * len(t):
        raise ValueError("可用姿态不足，请将双肩和运动关节保持在画面内")
    first = valid[t[valid] - t[valid[0]] <= .45]
    if len(first) < 3:
        raise ValueError("起势可见帧太少，请保持一秒")
    usable = np.flatnonzero((seen.mean(axis=0) >= .80) & (seen[first].mean(axis=0) >= .75))
    if not len(usable):
        raise ValueError("没有持续可见的关节")
    origin = np.nanmedian(xyz[first][:, usable], axis=0)
    dist = np.linalg.norm(xyz[:, usable] - origin, axis=-1)
    amplitude = np.nanquantile(dist, .92, axis=0)
    noise = np.nanquantile(dist[first], .85, axis=0)
    # Avoid learning spurious motion of facial landmarks or jitter in the static torso.
    use = (amplitude > np.maximum(.16, 5*noise)) & (amplitude >= .24 * amplitude.max())
    if not use.any():
        raise ValueError("运动相对抖动太小，或开始时没有停稳。请调整机位后重试")
    ids = usable[use]
    good = np.flatnonzero(seen[:, ids].all(axis=1))
    if len(good) < .72 * len(samples):
        raise ValueError("示范中运动关节遮挡过多")
    r = np.linalg.norm(dist[good][:, use], axis=1)
    r /= np.quantile(r, .93)
    # A peak is bracketed by two visits to rest. Do not cut by a fixed period.
    windows = []
    left = peak = prev = None
    for i, radius in zip(good, r):
        if prev is not None and t[i]-t[prev] > .4:
            left = peak = None
        prev = i
        if radius <= .13:
            if peak is not None and t[i]-t[left] >= .36:
                windows.append((left, peak[1], i))
            peak, left = None, i
        elif left is not None and radius >= .68 and (peak is None or radius > peak[0]):
            peak = radius, i
    if len(windows) < 3:
        raise ValueError(f"只找到 {len(windows)} 次完整往返，至少需要 3 次。每次回到相同起势")
    if len(windows) > 20:
        raise ValueError("周期过多，请选取连续的 4 至 6 次示范")
    cycles = []
    for k, (i, j, end) in enumerate(windows):
        # Include some real rest frames on both sides for the runtime replay.
        lo = 0 if not k else (windows[k-1][2]+i)//2
        hi = len(t)-1 if k+1 == len(windows) else (end+windows[k+1][0])//2
        start = max(lo, np.searchsorted(t, t[i]-.38))
        stop = min(hi+1, np.searchsorted(t, t[end]+.38, side='right'))
        cycles.append((samples[start:stop], t[j]))
    return ids, cycles


def _repeated_rest(samples):
    """Fallback when recording starts mid-cycle. Find a frequently revisited dwell,
    then use the first stable visit. Subsample candidates to cap the cost."""
    x = np.stack([s.xy for s in samples])
    reliable = np.isfinite(x).all(axis=2).mean(axis=0) >= .90
    if not reliable.any():
        return None
    x = x[:,reliable,:]
    t = np.array([s.t for s in samples])
    best,dist = 0,None
    for anchor in x[::max(1,len(x)//72)]:
        if not np.isfinite(anchor).all():
            continue
        d = np.linalg.norm(x-anchor,axis=2).max(axis=1)
        score = int((d < .23).sum())
        if score > best:
            best,dist = score,d
    if dist is None or best < .10*len(t):
        return None
    for i in np.flatnonzero(dist<.23):
        j = np.searchsorted(t,t[i]+.46)
        if j-i>=3 and np.all(dist[i:j]<.23):
            return int(i)
    return None


def _prototype(ids, cycle, size):
    samples, turn_t = cycle
    x = np.stack([s.xy[ids] for s in samples])
    mask = np.isfinite(x).all(axis=(1, 2))
    t = np.array([s.t for s in samples])[mask]
    x = x[mask]
    j = int(np.searchsorted(t, turn_t))
    if j < 3 or len(x)-j < 4:
        raise ValueError("去程或回程采样太少，请放慢动作")
    a = np.median(np.concatenate([x[:3], x[-3:]]), axis=0)
    b = np.median(x[j-1:j+2], axis=0)
    delta = b-a
    amplitude = float(np.linalg.norm(delta))
    if amplitude < .15:
        raise ValueError("起点和转折点过近")
    u = ((x-a)*delta).sum(axis=(1, 2)) / amplitude**2
    branches = []
    for sl in (slice(0, j+1), slice(None, j-1, -1)):
        q, y = u[sl], x[sl]
        if np.max(np.maximum.accumulate(q)-q) > .24:
            raise ValueError("一次往返内发生多次明显反向，当前模板无法稳定描述")
        order = np.argsort(q)
        grid = np.linspace(0., 1., size)
        path = np.stack([np.interp(grid, q[order], v[order])
                         for v in y.reshape(len(y), -1).T], axis=1).reshape(size, len(ids), 2)
        path[0], path[-1] = a, b
        branches.append(path)
    diff = np.linalg.norm(branches[0]-branches[1], axis=(1,2)).max()
    if diff > .31 * amplitude:
        raise ValueError("去程和回程路径差异太大，暂不适合单一往返模板")
    return np.mean(branches, axis=0)


def _build(ids, examples, curves, split):
    path = np.median(curves, axis=0)
    scale = np.linalg.norm(path[-1]-path[0]) / np.sqrt(len(ids))
    if scale < .16:
        raise ValueError("不同示范的运动方向不一致")
    durations = [s[-1].t-s[0].t for s, _ in examples]
    lim = replace(Limits(), min_time=max(.28, min(.6, .19*float(np.median(durations)))),
                  max_time=max(6., min(25., 3.*float(np.median(durations)))))
    tmp = Template(ids, path, .1, lim, len(examples))
    project = Projector(tmp)
    residuals, peaks = [], []
    for samples, _ in examples:
        obs = [project(s) for s in samples]
        residuals.extend(o.error for o in obs if o.error is not None)
        peaks.append(max(o.progress for o in obs if o.progress is not None))
    # Noise floor and slack are initial engineering choices, in shoulder widths.
    radius = max(.105, float(np.quantile(residuals, .97))*1.12 + .035)
    if radius > .44*scale + .08:
        raise ValueError("轨迹分散，无法形成可靠路径。请保持相同站位和动作")
    turn = round(float(np.clip(np.quantile(peaks, .15)-.105, .79, .90)), 5)
    return replace(tmp, radius=radius, paired=split and paired_path(ids,path),
                   limits=replace(lim, turn=turn, turn_exit=round(turn-.14,5)))


def _calibrate_turn(model,folds):
    """Estimate a sustained, weaker-side peak from out-of-fold projections.
    A single high frame or the stronger side must not determine the target.
    Keep the original floor, plus a bound on the change from the pooled fit.
    """
    if not model.paired:
        return model, []
    peaks = []
    for fold,clip in folds:
        measure = Measure(replace(fold,checks=model.checks,driver=model.driver))
        track = [measure(s) for s in clip]
        pair = []
        for side in ("left","right"):
            best = 0.
            for i,m in enumerate(track):
                if m.support < model.limits.support:
                    continue
                floor = 1.
                for j in range(i,len(track)):
                    obs = track[j]
                    v = getattr(obs,side).progress
                    if (v is None or obs.support < model.limits.support
                            or (j>i and obs.t-track[j-1].t>model.limits.gap)):
                        break
                    floor = min(floor,v)
                    if obs.t-m.t >= model.limits.hold:
                        best = max(best,floor)
                        break
            pair.append(best)
        peaks.append(round(min(pair),5))
    old = model.limits
    turn = round(float(np.clip(np.quantile(peaks,.15)-.105,
                                max(.79,old.turn-.045),old.turn)),5)
    if turn == old.turn:
        return model, peaks
    # The return gate and middle-band observation window describe passage.
    # Keep them independent of peak amplitude when sampling is sparse.
    tuned = replace(model,limits=replace(old,turn=turn))
    # This final calibration uses all demonstrations. Recheck the fitted model on
    # original and perturbed clips, without modifying the held-out selection scores.
    from motion_selection import probes
    for _,clip in folds:
        for _,expected,samples in [("original",1,clip),*probes(model,clip)]:
            a,b = Counter(model),Counter(tuned)
            for s in samples:
                a.update(s)
                b.update(s)
            if abs(b.count-expected)>abs(a.count-expected):
                return model,peaks
    return tuned,peaks


def train(samples, knots=9, split=True, all_points=False, optimize=True, *, joint=False,
          segments=None):
    """Return a frozen model and a within-session consistency diagnostic.
    Cycle discovery and joint selection are shared, so this is not independent validation.
    """
    started = perf_counter()
    if not 2 <= knots <= 33:
        raise ValueError("路径节点数必须在 2 至 33 之间")
    signs = {s.facing for s in samples if s.facing}
    if len(signs)>1 or any(s.pose_reason=="TURNED_TOO_FAR" for s in samples):
        raise ValueError("肩线反转或侧身过大，当前视角无法稳定示范")
    # Shoulder width can grow when raising arms. A varying torso ratio alone
    # does not prove a view change and must not invalidate the whole lesson.
    skip = 0
    if segments is not None:
        # Internal, already delimited by the streaming guide. Never from JSON.
        ids, cycles = segments
        if len(cycles)<3 or len({s.subject for s in samples})!=1 or any(
                t.t<=s.t for s,t in zip(samples,samples[1:])):
            raise ValueError("示范不连续，请保持同一人入镜")
    else:
        try:
            ids, cycles = _find_cycles(samples)
        except ValueError:
            if len(samples)<24 or len({s.subject for s in samples})>1 or any(
                    t.t<=s.t for s,t in zip(samples,samples[1:])):
                raise
            skip = _repeated_rest(samples)
            if not skip:
                raise
            ids, cycles = _find_cycles(samples[skip:])
    if all_points:
        if not all(np.isfinite(s.xy).all() for s in samples):
            raise ValueError("全 17 点对照需要完整的示范数据")
        ids = np.arange(17)
    # Compare independent representations before the first pooled body fit.
    # Keep the historical route as a control, including its optional late search.
    if segments is not None and joint and split and optimize and not all_points:
        from motion_early import compare
        return compare(ids,cycles,samples,knots,signs,started,
                       lambda: _classic(samples,ids,cycles,knots,split,optimize,joint,
                                        signs,skip,perf_counter()))
    return _classic(samples,ids,cycles,knots,split,optimize,joint,signs,skip,started)


def _classic(samples,ids,cycles,knots,split,optimize,joint,signs,skip,started):
    curves = [_prototype(ids, c, knots) for c in cycles]
    model = _build(ids, cycles, curves, split)
    identified = perf_counter()
    held, folds, ranking = [], [], []
    for k, (clip, _) in enumerate(cycles):
        fold = _build(ids, cycles[:k]+cycles[k+1:], curves[:k]+curves[k+1:], split)
        folds.append((fold,clip))
        counter = Counter(fold)
        for s in clip:
            counter.update(s)
        held.append(counter.count)
    original_turn, sustained = model.limits.turn,[]
    if optimize:
        from motion_selection import select
        if any(f.paired != model.paired for f,_ in folds):
            raise ValueError("各次示范在双侧对称性上不一致，请重做")
        model, ranking = select(model, folds)
        model, sustained = _calibrate_turn(model,folds)
        model = _context(model,ids,cycles,samples,signs,original_turn)
        held = ranking[0]["held"]
    if held.count(1) < .8*len(held):
        raise ValueError(f"逐次留出回放只通过 {held.count(1)}/{len(held)}，请完整回到起点，保持动作一致")
    guard_trials = []
    phase_report = {}
    if optimize:
        from motion_constraints import select_guards
        from motion_phases import select_phases
        model,guard_trials = select_guards(model, cycles, folds)
        before_phase = perf_counter()
        model,phase_report = select_phases(model,cycles,folds)
        phase_report["ms"] = round((perf_counter()-before_phase)*1000,2)
    joint_report = {"status":"off"}
    if optimize and joint:
        from motion_joint import search
        start_joint = perf_counter()
        model,joint_report = search(model,cycles,folds,samples[skip:])
        joint_report["ms"] = round(1000*(perf_counter()-start_joint),2)
    validated = perf_counter()
    # Compile once through the same portable parameter schema used by the client.
    compiled = Template.parse(model.export())
    if model.phases:
        model = compiled
    timing_ms = dict(identify=round(1000*(identified-started),2),
                     validate=round(1000*(validated-identified),2),
                     export_check=round(1000*(perf_counter()-validated),3))
    return model, dict(cycles=len(cycles), held=held, joints=ids.tolist(), skipped=skip,
                       guard_trials=guard_trials,phase_report=phase_report,timing_ms=timing_ms,
                       joint_report=joint_report,
                       radius=round(model.radius, 4), knots=knots, paired=model.paired,
                       checks=model.checks,driver=model.driver,ranking=ranking,
                       original_turn=original_turn,sustained=sustained,turn=model.limits.turn)


def _context(model,ids,cycles,samples,signs,original_turn):
    # Train a separate observable-only signal for movements with vertical excursion.
    # It can report one-sided evidence, never bilateral completion.
    axis = []
    for j in ids:
        if j==0:
            continue
        starts,turns=[],[]
        for clip,t in cycles:
            for s in clip:
                if s.heights is None or not np.isfinite(s.heights[j]):
                    continue
                if abs(s.t-t) <= .14:
                    turns.append(s.heights[j])
                elif min(s.t-clip[0].t,clip[-1].t-s.t) <= .14:
                    starts.append(s.heights[j])
        if len(starts)>=len(cycles) and len(turns)>=len(cycles):
            a,b=float(np.median(starts)),float(np.median(turns))
            if .18 < abs(a-b) and max(abs(a),abs(b))<12:
                axis.append((int(j),round(a,5),round(b,5)))
    # If a moving endpoint has a stationary neighbour on its kinematic chain,
    # retain that invariant to reject unrelated movements with the same height.
    parents = {9:7,10:8,15:13,16:14}
    anchors = []
    for j,_,_ in axis:
        p = parents.get(j)
        if p is None or p in ids:
            continue
        values = [s.heights[p] for clip,_ in cycles for s in clip
                  if s.heights is not None and np.isfinite(s.heights[p])]
        if len(values) < .9*sum(len(clip) for clip,_ in cycles):
            continue
        center = float(np.median(values))
        spread = float(np.quantile(np.abs(np.asarray(values)-center),.95))
        if spread < .075 and abs(center)<11:
            anchors.append((p,round(center,5),round(max(.12,spread*3),5)))
    model = replace(model,facing=next(iter(signs),0),axis=tuple(axis),
                    axis_turn=original_turn if axis else None,anchors=tuple(anchors))
    # Enable vertical scale calibration only if the torso was a stable reference.
    if np.all(ids < 11):
        trunk = np.array([s.xy[11:13,1].mean() for s in samples])
        visible = trunk[np.isfinite(trunk)]
        if len(visible) >= .9*len(samples):
            median = float(np.median(visible))
            spread = np.quantile(abs(visible-median), .90)
            if .5 < median < 4. and spread < .04*median:
                terms=[v for s in samples if (v:=view_terms(s.xy)) is not None]
                front = (len(terms)>=.9*len(samples) and
                         np.max(abs(np.median(terms,axis=0)))<.02 and
                         np.quantile(np.abs(terms),.9)<.055)
                model = replace(model, trunk=round(median,6),rectify=bool(front and model.paired))
    return model
