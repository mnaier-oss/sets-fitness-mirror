"""Secondary, image-vertical evidence. Never adds to the primary rep count."""
from dataclasses import replace
import math

from exercises.base import ArmCycleMachine, ArmState
from config import AppConfig
from exercises.learned import Counter, LearnedRules, Measurement, MotionSignal, template_timing
from motion_path import Observation


class AxisObserver:
    """Each candidate must be a complete cycle on ONE side. No cross-side stitching."""

    def __init__(self, model):
        self.axes = [[r for r in model.axis if r[0]%2==k] for k in (1,0)]
        self.enabled = model.paired and all(self.axes)
        if not self.enabled:
            return
        self.c = replace(model.limits,turn=model.axis_turn or model.limits.turn)
        self.anchors = [[r for r in model.anchors if r[0]%2==k] for k in (1,0)]
        # Run the identical timing and bilateral coordinator on the new measurements.
        vertical = replace(model, limits=self.c,checks=tuple(k for k in model.checks if k!="path"),
                           driver=None,guards=(),phases=(),basis="body")  # diagnostic only, never a primary count
        self.both = Counter(vertical)
        timing = template_timing(AppConfig(),vertical)
        self.signals = [MotionSignal(self.c) for _ in self.axes]
        self.arms = [ArmCycleMachine(side,LearnedRules(vertical),timing) for side in ("left","right")]
        self.prev = [None,None]
        self.subject = None
        self.total = 0
        self.recent = []

    def measure(self,s,rows,anchors):
        if s.heights is None:
            return None
        if any(not math.isfinite(s.heights[i]) or abs(s.heights[i]-center)>tol
               for i,center,tol in anchors):
            return None
        values = [max(0.,min(1.,(float(s.heights[i])-a)/(b-a))) for i,a,b in rows
                  if math.isfinite(s.heights[i])]
        return sum(values)/len(values) if values else None

    def update(self,s):
        if not self.enabled:
            return None
        if s.subject != self.subject:
            self.prev = [None,None]
            self.recent.clear()
            self.subject = s.subject
        t = s.t
        self.recent = [(cycle,side) for cycle,side in self.recent
                       if t-cycle.end_ts <= self.c.max_time]
        values = [self.measure(s,rows,anchors) for rows,anchors in zip(self.axes,self.anchors)]
        obs = [Observation(v,None,float(v is not None)) for v in values]
        pair = self.both.consume(Measurement(t,s.subject,*obs,min(o.support for o in obs)))
        events = []
        for i,(arm,p) in enumerate(zip(self.arms,values)):
            last = self.prev[i]
            if last is None or t-last[0]>self.c.gap:
                arm.reset()
                self.signals[i].mid = None
                last = self.prev[i] = None
            if p is None:
                # Keep a measured crossing until its normal time limit. A
                # dropped frame does not negate what was already observed.
                # The arm receives no value here and cannot finish unseen.
                arm.update(t,None,None)
                continue
            v = (p-last[1])/(t-last[0]) if last else 0.
            self.prev[i] = t,p
            state = arm.update(t,self.signals[i].value(t,True,p,v),None)
            if state.state is ArmState.COMPLETED:
                current = state.cycle
                # A second turn without returning to rest can leave the arms
                # with different top times for the very same excursion.
                duplicate = next((j for j,(other,side) in enumerate(self.recent)
                                  if side!=i and (abs(current.top_ts-other.top_ts)<=self.c.sync
                                  or (abs(current.start_ts-other.start_ts)<=self.c.sync
                                  and abs(current.end_ts-other.end_ts)<=self.c.sync))),None)
                if duplicate is None:
                    self.total += 1
                    events.append(dict(side=arm.side,top=current.top_ts,end=t))
                    self.recent.append((current,i))
                else:
                    self.recent.pop(duplicate)
                arm.release("OBSERVED")
        return dict(left=values[0],right=values[1],candidate=self.total,events=events,
                    bilateral=pair["count"],top=pair["event_top"])
