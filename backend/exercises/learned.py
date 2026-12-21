"""Data adapter for SETS ExerciseRules. The original machines own all cycle transitions,
timers, bilateral matching, counting and RepEvent issuance.
"""
from dataclasses import dataclass, replace
from typing import NamedTuple

from config import AppConfig
from exercises.base import ExerciseRecognizer, ExerciseRules
from motion_path import Observation, Projector, view_terms, rectify_xy, reframe
from motion_constraints import check_turn
from motion_phases import PhaseMonitor, DirectionMonitor


@dataclass(frozen=True)
class MotionValue:
    valid: bool
    progress: float
    velocity: float
    crossed: bool = False
    turn_ok: bool = True


class MotionSignal:
    """Preserve a measured passage through the middle during confirmation.
    A fast return may exit the band before the FSM's hold timer expires.
    """
    def __init__(self, limits):
        self.c = limits
        self.mid = None

    def value(self,t,valid,p,v):
        c = self.c
        if not valid:
            self.mid = None
        elif (c.home+c.depart)/2 <= p <= (c.turn_exit+c.turn)/2:
            # A real sample in the inner half of either hysteresis band
            # also establishes passage, even if the next frame arrives late.
            self.mid = t
        crossed = self.mid is not None and 0 <= t-self.mid <= min(c.gap,3*c.hold)
        return MotionValue(valid,p,v,crossed)


@dataclass(frozen=True)
class MotionFrame:
    timestamp: float
    left: MotionValue
    right: MotionValue
    pose_valid: bool
    subject: int
    off_path: bool
    unsafe_view: bool = False
    sample: object = None


class LearnedRules(ExerciseRules):
    def __init__(self, template):
        self.c = template.limits
        self.mid = "middle" in template.checks
        self.direction = "direction" in template.checks

    def in_bottom(self, arm, frame):
        return arm.progress <= self.c.home

    def left_bottom(self, arm, frame):
        return arm.progress >= self.c.depart and (not self.mid or arm.crossed or arm.progress <= self.c.turn_exit)

    def is_rising(self, arm, frame):
        return not self.direction or arm.velocity > 0

    def in_top(self, arm, frame):
        return arm.progress >= self.c.turn and arm.turn_ok

    def left_top(self, arm, frame):
        return arm.progress <= self.c.turn_exit and (not self.mid or arm.crossed or arm.progress >= self.c.depart)

    def measure(self, arm):
        return arm.progress


def template_timing(config,template):
    c = template.limits
    return replace(config.timing, min_rep_duration=c.min_time, max_rep_duration=c.max_time,
                   confirm_time=c.hold, bottom_confirm_time=c.hold, top_hold_duration=c.hold,
                   single_arm_counts=False, keypoint_loss_tolerance=c.gap,
                   bilateral_sync_window=c.sync if "sync" in template.checks else 1.5)


class LearnedRecognizer(ExerciseRecognizer):
    name = "learned"

    def __init__(self, config, template):
        self.template = template
        self.previous_t = self.subject = self.off_since = self.last_good = None
        self.monitors = {side:PhaseMonitor(template,side) for side in ("left","right")} if template.phases else {}
        self.stable = DirectionMonitor(template) if template.basis!="body" else None
        self.phase_reason = ""
        super().__init__(replace(config, timing=template_timing(config,template)))

    def make_rules(self, side):
        return LearnedRules(self.template)

    def update(self, frame):
        c,t = self.template.limits, frame.timestamp
        # Use the existing reset mechanism on track discontinuity or sustained bad geometry.
        # A missing endpoint cannot be accepted by the legacy arm-out-of-view shortcut.
        if ((self.previous_t is not None and (self.subject != frame.subject or t-self.previous_t > c.gap))
                or (self.last_good is not None and t-self.last_good > c.gap)):
            self._reset_tracking()
        self.previous_t,self.subject = t,frame.subject
        if frame.pose_valid:
            self.last_good = t
        if frame.unsafe_view:
            self._reset_tracking()
        aligned = True
        if self.stable:
            aligned,violation = self.stable.update(frame.sample,t)
            if violation and not self.phase_reason:
                self._reset_tracking()
                self.phase_reason = "REFERENCE_MOVED"
                return []
        if self.phase_reason:
            # Keep the first explanation visible until both signals return home.
            # Avoid reinterpreting the remainder of a rejected return as a new ascent.
            if not aligned or not frame.pose_valid or max(frame.left.progress,frame.right.progress)>c.home:
                return []
            self.phase_reason = ""
        if frame.off_path:
            if self.off_since is None:
                self.off_since = t
            if t-self.off_since >= c.off_path:
                self._reset_tracking()
        else:
            self.off_since = None
        for side,monitor in self.monitors.items():
            arm = self._left if side=="left" else self._right
            failure = monitor.update(arm.state.value,getattr(frame,side),t,frame.sample)
            if failure:
                self._reset_tracking()
                self.phase_reason = failure
                return []
        return super().update(frame)

    def output(self):
        state = super().output()
        if self.phase_reason:
            state.reason = self.phase_reason
        return state

    def restart_cycles(self, reason="RESTART"):
        self.phase_reason = ""
        if self.stable:
            self.stable.clear()
        for monitor in self.monitors.values():
            monitor.clear()
        super().restart_cycles(reason)

    def _reset_tracking(self):
        self.phase_reason = ""
        if self.stable:
            self.stable.clear()
        for monitor in self.monitors.values():
            monitor.clear()
        self._left.reset()
        self._right.reset()
        self._coordinator.reset()
        self.off_since = self.last_good = None


class Measurement(NamedTuple):
    t: float
    subject: int
    left: object
    right: object
    support: float


class Measure:
    """Project the two sides independently if mirror symmetry is evident in the lesson."""
    def __init__(self, model):
        self.full = Projector(model)
        self.model = model
        self.paired = model.paired
        if self.paired:
            self.parts = [Projector(replace(model, paired=False, joints=model.joints[i::2],
                         axis=(),anchors=(),axis_turn=None,guards=(),phases=(),basis="body",
                         path=model.path[:, i::2], limits=replace(model.limits, support=.15)))
                          for i in range(2)]
            self.left_share = float(self.full.share[::2].sum())

    def scalar(self, s, m, driver):
        if driver is None:
            return m
        result = []
        for part,obs in zip(self.parts if self.paired else [self.full],(m.left,m.right)):
            row,axis = driver
            a,b = part.model.path[0,row,axis],part.model.path[-1,row,axis]
            x = float(s.xy[part.ids[row],axis])
            p = max(0.,min(1.,(x-a)/(b-a))) if x==x and obs.progress is not None else None
            result.append(Observation(p,obs.error,obs.support))
        return m._replace(left=result[0],right=result[-1])

    def __call__(self,s):
        s = reframe(s,self.model.joints,self.model.basis)
        if self.model.driver is not None and "path" not in self.model.checks:
            row,_ = self.model.driver
            step = 2 if self.paired else 1
            ids = self.model.joints[row*step:row*step+step]
            ok = all(s.confidence[i]>0 for i in ids)
            bare = Observation(0. if ok else None, None, float(ok))
            return self.scalar(s,Measurement(s.t,s.subject,bare,bare,float(ok)),self.model.driver)
        if self.paired:
            a,b = [p(s) for p in self.parts]
            support = self.left_share*a.support + (1-self.left_share)*b.support
        else:
            # A single global projection is the experimental control. Mirror the same
            # observation into both inputs, without claiming independent side evidence.
            a = b = self.full(s)
            support = a.support
        return self.scalar(s,Measurement(s.t,s.subject,a,b,support),self.model.driver)


class Counter:
    """Convert observations into the same six ExerciseRules inputs for every lesson."""
    def __init__(self, model):
        from exercise_manager import ExerciseManager
        self.model = model
        self.measure = Measure(model)
        self.manager = ExerciseManager(AppConfig())
        self.manager.start_template(model)
        self.prev = None
        self.signals = {k:MotionSignal(model.limits) for k in ("left","right")}
        self.count = 0
        self.calibration = []
        self.terms,self.perspective = [],None
        self.widths = []
        self.width_ref = self.trunk_ref = None
        self.scale = 1.

    def _view_issue(self,s):
        if s.pose_reason in ("TURNED_TOO_FAR","TOO_FAR_OR_TURNED","SHOULDER_TOO_NARROW",
                             "FRAME_SKEWED","SHOULDERS_TILTED","TRUNK_TILTED"):
            return "VIEW_CHANGED"
        if s.pose_reason=="SHOULDER_NOT_VISIBLE":
            return "SHOULDER_LOST"
        if self.model.facing and s.facing and s.facing != self.model.facing:
            return "SIDE_FLIP"
        if s.xy[12,0] < s.xy[11,0]-.1:
            return "SIDE_FLIP"
        trunk = .5*(s.xy[11,1]+s.xy[12,1])
        has_trunk = .5<trunk<4.
        if s.width>0 and s.pose_reason=="OK" and has_trunk and len(self.widths)<6:
            self.widths.append(s.width)
            if len(self.widths)==6:
                self.width_ref = sum(sorted(self.widths)[2:4])/2
        if self.trunk_ref and has_trunk:
            if abs(self.trunk_ref/trunk-1) > .135:
                return "VIEW_CHANGED"
        elif not has_trunk and self.width_ref and s.width and s.width < self.width_ref*.74:
            # Without hips we cannot distinguish rotation from walking away.
            return "VIEW_UNCERTAIN"
        return ""

    def update(self, sample):
        if self.prev and self.prev.subject != sample.subject:
            self.calibration, self.scale = [], 1.
            self.terms,self.perspective = [],None
            self.widths, self.width_ref, self.trunk_ref = [], None, None
        issue = self._view_issue(sample)
        if issue:
            blank = Observation(None,None,0.)
            return self.consume(Measurement(sample.t,sample.subject,blank,blank,0.),issue)
        if self.model.trunk is not None and len(self.calibration) < 6 and sample.pose_reason=="OK":
            # Only the initial six frames. Avoid fitting away later movement.
            torso = .5*(sample.xy[11,1]+sample.xy[12,1])
            if .5 < torso < 4.:
                self.calibration.append(float(torso))
            if len(self.calibration)==6 and all(.5 < v < 4 for v in self.calibration):
                x = sorted(self.calibration)
                median = .5*(x[2]+x[3])
                ratio = self.model.trunk/median
                if x[-1]-x[0] < .08*median:
                    self.trunk_ref = median
                if x[-1]-x[0] < .08*median and .05 < abs(ratio-1) <= .16:
                    self.scale = ratio
        if self.model.rectify and self.model.trunk and len(self.terms)<12:
            term = view_terms(sample.xy)
            if term is not None:
                self.terms.append(term)
            if len(self.terms)==12 and self.trunk_ref:
                ks,qs = [sorted(v) for v in zip(*self.terms)]
                k,q = (ks[5]+ks[6])/2,(qs[5]+qs[6])/2
                ratio = self.model.trunk/self.trunk_ref
                if (.84<=ratio<=.98 and .02<abs(k)<.115 and abs(q)<.11
                        and ks[-2]-ks[1]<.055 and qs[-2]-qs[1]<.055):
                    self.perspective = k,q
                    self.scale = ratio
        if self.scale != 1. or self.perspective:
            xy = rectify_xy(sample.xy,*self.perspective) if self.perspective else sample.xy.copy()
            xy[:,1] *= self.scale
            mask=sample.confidence.copy()
            mask[xy[:,0]!=xy[:,0]]=0
            sample = replace(sample,xy=xy,confidence=mask)
        return self.consume(self.measure(sample),sample=sample)

    def consume(self, m, issue="", *, sample=None):
        t,subject,a,b,support = m
        if self.prev and t <= self.prev.t:
            raise ValueError("时间戳须严格递增")
        c = self.model.limits
        valid = a.progress is not None and b.progress is not None and support >= c.support
        err = ((a.error**2+b.error**2)/2)**.5 if valid and a.error is not None else None
        # At the last knot a projection saturates. Extra reach contributes to
        # the residual as well as transverse error. Allow equal squared-error
        # budgets only once both arms have reached the turn.
        bound = self.model.radius
        if valid and min(a.progress,b.progress) >= c.turn:
            bound *= 2**.5
        off = valid and "path" in self.model.checks and err > bound
        failures = {}
        def value(obs, side):
            v = 0.
            if valid and self.prev and subject == self.prev.subject and t-self.prev.t <= c.gap:
                prev = getattr(self.prev,side).progress
                if prev is not None:
                    v = (obs.progress-prev)/(t-self.prev.t)
            if self.prev and self.prev.subject != subject:
                self.signals[side] = MotionSignal(c)
            if not valid and not issue:
                return MotionValue(False,0.,0.)
            signal = self.signals[side].value(t,valid and not off,obs.progress or 0.,v)
            if signal.valid and self.model.guards and signal.progress >= c.turn:
                failure = check_turn(self.model, sample, side)
                if failure:
                    failures[side] = failure
                    return replace(signal,turn_ok=False)
            return signal
        frame = MotionFrame(t,value(a,'left'),value(b,'right'),valid and not off,subject,off,bool(issue),sample)
        self.prev = m
        events = self.last_events = self.manager.process(frame)
        state = self.manager.state()
        self.count = state["rep_count"]
        reason = "UNSEEN" if not valid else "DEVIATION" if off else state["reason"]
        if failures:
            reason = next(iter(failures.values()))
        return dict(t=t, progress=(a.progress+b.progress)/2 if valid else None,
                    error=err,support=support,phase=state["left_state"],right=state["right_state"],
                    reason=issue or reason,count=self.count,event=bool(events),
                    event_top=events[0].top_ts if events else None,
                    bound=bound if "path" in self.model.checks else None)
