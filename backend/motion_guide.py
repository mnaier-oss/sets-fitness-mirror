"""Causal teaching for repeated excursions. All units are seconds or shoulder widths."""
from dataclasses import dataclass
import numpy as np

from exercises.learned import Counter
from motion_fit import _prototype, train
from motion_path import CHAINS, Template

POINTS = sorted({j for _,b,c in CHAINS.values() for j in (b,c)})
N_FIT = 4


@dataclass
class Cycle:
    clip: list
    turn: float
    ids: tuple
    curve: np.ndarray

    def matches(self, other):
        if self.ids != other.ids:
            return False
        # Compare trajectories by progress, not wall-clock speed. Preserve
        # excursion scale and direction, allow a small constant offset.
        x, y = self.curve-self.curve[0], other.curve-other.curve[0]
        scale = max(np.linalg.norm(x[-1]), np.linalg.norm(y[-1]))
        return (np.linalg.norm(x[-1]-y[-1]) <= .30*scale and
                np.linalg.norm(x-y,axis=(1,2)).max() <= .36*scale)


def describe(clip, origin):
    xy = np.stack([s.xy for s in clip])
    dist = np.linalg.norm(xy-origin,axis=2)
    # Ignore isolated spikes. A landmark must move for multiple observations.
    width = np.zeros(17)
    for j in POINTS:
        seen = np.isfinite(dist[:,j])
        if seen.mean() >= .9:
            width[j] = np.quantile(dist[seen,j],.9)
    if width.max() < .24:
        raise ValueError("这次位移不明显，请再完整做一次")
    ids = np.flatnonzero(width >= .40*width.max())
    if not np.isfinite(dist[:,ids]).all():
        raise ValueError("运动关节被挡住，请保持可见再做一次")
    # Require both sides to come back. A peak on one side cannot supply
    # completion evidence for another.
    if np.any(np.median(dist[-2:,ids],axis=0) > .30*width[ids]+.04):
        raise ValueError("还有关节没回到起点，请完整放回")
    radius = np.linalg.norm(dist[:,ids],axis=1)
    peak = int(np.argmax(np.convolve(radius,[.25,.5,.25],mode='valid')))+1
    turn = clip[peak].t
    curve = _prototype(ids,(clip,turn),9)
    return Cycle(clip,turn,tuple(map(int,ids)),curve)


class Guide:
    """One per Lesson. No exercise names, target repetition labels or future frames."""
    def __init__(self, start_at=0., *, allow_rebase=True):
        self.start_at = start_at  # capture clock, never the server's wall clock
        self.allow_rebase = allow_rebase
        self.alternate = None
        self.rebased = False
        self.anchor = None
        self.buffer = []
        self.cycles = []
        self.rejected = self.attempts = self.conflicts = 0
        self.peak = 0.
        self.returned = None
        self.near = []
        self.subject = self.facing = None
        self.last = None
        self.hint = "请保持起势，等待提示"
        self.pending = False
        self.settling = False
        # Extra observations belong to the counter only. A failed review may
        # promote the original, already matched clip to the next training fold.
        self.confirm_tail = []

    def status(self):
        n = len(self.cycles) - int(self.settling)
        prefix = f"已收集 {n} 次 · " if n else ""
        if self.last is not None and self.last < self.start_at:
            phase = "prepare"
        elif self.pending or self.settling:
            phase = "verify" if self.pending else "hold"
        elif self.anchor is None:
            phase = "locate"
        elif self.alternate and self.alternate.cycles:
            phase = "relocate"
        elif self.peak:
            phase = "return" if self.returned is not None else "moving"
        else:
            phase = "ready"
        return dict(accepted=n,rejected=self.rejected,attempts=self.attempts,
                    review=self.pending,phase=phase,rebased=self.rebased,hint=prefix+self.hint)

    def reset_motion(self):
        self.alternate = None
        self.confirm_tail.clear()
        if self.settling:
            self.cycles.pop()
            self.settling = False
        self.buffer.clear()
        self.near.clear()
        self.anchor = self.returned = None
        self.peak = 0.

    def reject(self, message):
        self.rejected += 1
        self.hint = message
        self.reset_motion()

    def _check_alternate(self, s):
        # A setup movement can end far from the first resting pose. A pause
        # alone could also be a long hold at the turn. Require two complete,
        # matching returns before accepting another origin, never after a rep.
        if self.cycles or not self.allow_rebase:
            return False
        if self.alternate is None:
            self.alternate = Guide(allow_rebase=False)
        other = self.alternate
        other.update(s)
        if other.rejected:
            self.alternate = None
            return False
        if len(other.cycles) < 2:
            return False
        self.reset_motion()
        self.anchor, self.cycles = other.anchor, other.cycles
        self.rebased = True
        self.hint = "已按重复动作修正起势，继续示范"
        return True

    def update(self, s):
        if self.pending:
            raise ValueError("请先验证已收集的示范")
        if self.last is not None and s.t <= self.last:
            raise ValueError("示范时间顺序异常")
        lost = self.last is not None and s.t-self.last > .4
        self.last = s.t
        # Only the trailing stillness window can help acquire home. A complete
        # movement made during the countdown must never become a demonstration.
        if s.t < self.start_at:
            if lost or s.pose_reason != "OK" or (self.buffer and
                    (s.subject, s.facing) != (self.buffer[-1].subject, self.buffer[-1].facing)):
                self.buffer.clear()
            if s.pose_reason == "OK":
                self.buffer.append(s)
                self._trim_start_window()
            self.hint = "摆好动作的起始姿势，保持半秒"
            return self.status()
        if self.buffer and self.subject is None:
            prev = self.buffer[-1]
            if lost or (s.subject, s.facing) != (prev.subject, prev.facing):
                self.buffer.clear()
                lost = False
        if s.pose_reason!="OK" or not np.isfinite(s.xy[POINTS]).all(axis=1).any():
            if self.peak:
                self.rejected += 1
            self.reset_motion()
            self.hint = "请正对镜头并露出运动关节"
            return self.status()
        if self.subject is None:
            self.subject,self.facing = s.subject,s.facing
        if self.subject!=s.subject or (self.facing and s.facing and s.facing!=self.facing):
            raise ValueError("人物或朝向改变，请重新开始示范")
        if lost:
            self.reject("采样中断，请保持起势再做一次")
        if self.settling:
            # The deployed counter also needs time to confirm the home state.
            # Never invent hold frames, or carry an interrupted hold forward.
            check = self.cycles[-1]
            ids = list(check.ids)
            if not np.isfinite(s.xy[ids]).all():
                self.reject("回程中断，请回到起点再补一次")
            else:
                self.confirm_tail.append(s)
                if s.t-self.settle_start >= .12:
                    self.pending = True
                    self.settling = False
                    self.hint = "请稍候，正在核对最后一次"
            return self.status()
        self.buffer.append(s)
        buf = self.buffer
        if self.anchor is None:
            self._trim_start_window()
            if s.t-buf[0].t < .5 or len(buf)<5:
                return self.status()
            x = np.stack([v.xy for v in buf])
            valid = np.isfinite(x).all(axis=(0,2))
            self.anchor = np.full((17,2),np.nan)
            self.anchor[valid] = np.median(x[:,valid],axis=0)
            # Once an active chain is known, unrelated still points cannot
            # stand in for an occluded wrist or ankle during reacquisition.
            required = list(self.cycles[-1].ids) if self.cycles else []
            if not valid[POINTS].any() or not valid[required].all() or np.nanmax(np.linalg.norm(
                    x[:,POINTS]-self.anchor[POINTS],axis=2)) > .15:
                self.anchor = None
                del buf[0]
                self.hint = "请先停在起点半秒" if valid[required].all() else "请露出示范时的运动关节"
                return self.status()
            if buf[0].t < self.start_at:
                buf[:] = [v for v in buf if v.t >= self.start_at]
            self.hint = "请再完整做一次" if self.cycles else "起势已锁定，可以开始示范"
        if len(buf)<3:
            return self.status()
        x = np.stack([v.xy for v in buf[-3:]])
        distances = np.linalg.norm(x[:,POINTS]-self.anchor[POINTS],axis=2)
        # A missing point cannot manufacture a return to zero.
        r = np.median(distances,axis=0)
        if not np.isfinite(r).any():
            self.reject("关节不可见，请回到起点")
            return self.status()
        level = float(np.nanmax(r))
        if not self.peak and level < .24:
            while len(buf)>5 and s.t-buf[1].t>.45:
                del buf[0]
            return self.status()
        self.peak = max(level,self.peak)
        away = level > max(.09,.24*self.peak)
        if not away:
            self.alternate = None
        elif self._check_alternate(s):
            return self.status()
        if s.t-buf[0].t>12:
            self.reject("未观察到完整回程，请回到起点后再做")
            return self.status()
        if away:
            self.returned = None
            self.near.clear()
            if self.alternate and self.alternate.cycles:
                self.hint = "发现新的起势，再做一次确认"
            else:
                self.hint = "回到起势" if level < .9*self.peak else "做完去程，再回到起势"
            return self.status()
        if self.returned is None:
            self.returned = s.t
        # Reaching the outer home band is insufficient during a slow descent.
        # Wait for a local valley / plateau, or the noise floor at the origin.
        self.near.append((s.t,level))
        while len(self.near)>2 and self.near[1][0]<=s.t-.10:
            self.near.pop(0)
        descending = self.near[0][1]-level > .02*self.peak
        if s.t-self.returned < .10 or (level>.04*self.peak and descending):
            self.hint = "请在起点稍停"
            return self.status()
        try:
            cycle = describe(buf[:],self.anchor)
        except ValueError as exc:
            self.reject(str(exc))
            return self.status()
        self.reset_motion()
        # Complete linkage prevents a chain of small changes silently switching
        # movement or side. Do not choose a convenient majority after a switch.
        if not all(cycle.matches(c) for c in self.cycles):
            self.conflicts += 1
            if self.conflicts>=2:
                raise ValueError("连续两次的侧别、方向或幅度改变，请确认目标后重新示范")
            self.reject("侧别、方向或幅度与之前不同，请按原动作补一次")
            self.anchor = np.median(x,axis=0)
            return self.status()
        self.conflicts = 0
        self.cycles.append(cycle)
        self.settling = len(self.cycles)==N_FIT+1
        self.settle_start = s.t
        # Local home for the next excursion. No training frame is reused
        # in the prospective confirmation clip.
        self.anchor = np.median(x,axis=0)
        self.hint = ("请停在起点" if self.settling else
                     "再做一次用于验证" if len(self.cycles)==N_FIT else "继续同一动作")
        return self.status()

    def _trim_start_window(self):
        while len(self.buffer)>5 and self.buffer[1].t <= self.last-.5:
            del self.buffer[0]

    def review(self, joint):
        if not self.pending:
            raise ValueError("还缺完整示范，请继续")
        self.pending = False
        self.attempts += 1
        *fit, check = self.cycles
        ids = np.array(fit[0].ids)
        cycles = [(c.clip,c.turn) for c in fit]
        samples = [s for c in fit for s in c.clip]
        try:
            model,stats = train(samples,joint=joint,segments=(ids,cycles))
            template = model.export()
            # Fresh state and only the as-yet unused final excursion.
            counter = Counter(Template.parse(template))
            for s in check.clip + self.confirm_tail:
                counter.update(s)
            if counter.count!=1:
                raise ValueError("新一次未被模板稳定识别")
        except ValueError as exc:
            if self.attempts>=3:
                raise ValueError("三次验证未通过，请检查站位和动作一致性。"+str(exc)) from exc
            self.cycles.pop(0)
            # We already have an observed home. Keep only the reference,
            # never its frames, if the confirmation tail stayed there.
            # Reuse the initial stationarity bound. A jump or lost landmark
            # still requires the usual half-second reacquisition.
            delta = np.stack([s.xy[POINTS] for s in self.confirm_tail]) - self.anchor[POINTS]
            stable = np.isfinite(delta).all() and np.max(np.linalg.norm(delta,axis=2)) <= .15
            home = self.anchor if stable else None
            self.reset_motion()
            self.anchor = home
            self.hint = ("验证未通过，请再完整做一次" if stable else
                         "验证未通过，请保持起势后补一次")
            return None
        stats["guide"] = dict(fitted=len(fit),confirmed=1,rejected=self.rejected,rebased=self.rebased,
                              attempts=self.attempts,through=self.confirm_tail[-1].t,
                              turns=[float(c.turn) for c in self.cycles])
        return dict(mode="preview",template=template,stats=stats)
