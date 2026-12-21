"""Numeric movement templates for a single excursion and return. No exercise IDs.
Coordinates are PoseFrame.local (unit = shoulder width), time is in seconds.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
from typing import NamedTuple

import numpy as np

OPTIONS = ("path", "middle", "direction", "sync")
CHAINS = {9:(5,7,9), 10:(6,8,10), 15:(11,13,15), 16:(12,14,16)}


@dataclass(frozen=True)
class Sample:
    t: float
    xy: np.ndarray
    confidence: np.ndarray
    subject: int = 0
    facing: int = 0
    width: float = 0.
    pose_reason: str = "OK"
    heights: np.ndarray | None = None

    @classmethod
    def from_pose(cls, pose, subject=0):
        mask = pose.valid & pose.visible & np.isfinite(pose.local).all(axis=1)
        ref = pose.frame
        # Raw image vertical axis is independent of projected shoulder width.
        confidence = pose.confidence
        raw = pose.keypoints_px[:,1]
        seen = (confidence >= .5) & np.isfinite(raw)
        heights = None
        if seen[5] and seen[6] and (seen[11] or seen[12]):
            shoulder = (raw[5]+raw[6])/2
            hip = (raw[11]+raw[12])/2 if seen[11] and seen[12] else raw[11 if seen[11] else 12]
            if hip-shoulder >= 40:
                heights = np.where(seen,(raw-shoulder)/(hip-shoulder),np.nan)
        return cls(pose.timestamp, np.where(mask[:, None], pose.local, np.nan),
                   np.where(mask, np.clip(np.nan_to_num(pose.confidence), 0, 1), 0), subject,
                   int(np.sign(ref.ex[0])) if ref else 0, ref.shoulder_width if ref else 0.,
                   pose.reason.value, heights)


@dataclass(frozen=True)
class Limits:
    home: float = .15
    depart: float = .27
    turn_exit: float = .72
    turn: float = .86
    support: float = .57
    hold: float = .055
    min_time: float = .36
    max_time: float = 12.
    gap: float = .40
    off_path: float = .12
    sync: float = .35


@dataclass(frozen=True)
class Template:
    joints: np.ndarray                 # COCO indices
    path: np.ndarray                   # K x J x 2, ordered from rest to turn
    radius: float                      # weighted RMS in shoulder widths
    limits: Limits
    cycles: int
    paired: bool = False
    checks: tuple = OPTIONS
    driver: tuple | None = None  # (row of the measured arm, u or v); None = full path
    trunk: float | None = None   # optional stable torso length in shoulder widths
    facing: int = 0
    axis: tuple = ()
    axis_turn: float | None = None
    anchors: tuple = ()
    rectify: bool = False
    guards: tuple = ()  # (distal joint, feature, target degrees, tolerance degrees)
    phases: tuple = ()  # (distal joint, leg, feature, target at 50%, slope, tolerance)
    basis: str = "body"  # only the path measurements change coordinates

    def __post_init__(self):
        p, ids, c = self.path, self.joints, self.limits
        if (ids.ndim != 1 or ids.dtype.kind not in 'iu' or not 1 <= len(ids) <= 17
                or np.any((ids < 0) | (ids > 16)) or len(set(ids)) != len(ids)
                or p.ndim != 3 or p.shape[1:] != (len(ids), 2) or not 2 <= len(p) <= 33
                or not np.isfinite(p).all() or np.max(abs(p)) > 20
                or np.linalg.norm(p[0]-p[-1]) < .10 or not .01 <= self.radius <= 5
                or not isinstance(self.cycles, int) or not 1 <= self.cycles <= 10000):
            raise ValueError("动作模板的关键点、路径或容差无效")
        if (not all(type(v) in (float, int) and np.isfinite(v) for v in asdict(c).values())
                or not 0 <= c.home < c.depart < .5 < c.turn_exit < c.turn <= 1
                or not 0 < c.support <= 1 or not 0 < c.min_time < c.max_time <= 120
                or not 0 < c.hold <= c.off_path <= c.gap <= 2 or not 0 < c.sync <= 2):
            raise ValueError("动作模板的阈值或时间顺序无效")
        if type(self.paired) is not bool or (self.paired and not paired_path(ids, p)):
            raise ValueError("无法将该路径分成对应的左右两侧")
        if self.trunk is not None and (type(self.trunk) not in (float,int) or not .5 < self.trunk < 4.):
            raise ValueError("躯干参考长度无效")
        if self.facing not in (-1,0,1):
            raise ValueError("肩线方向无效")
        if type(self.rectify) is not bool:
            raise ValueError("透视校准参数无效")
        if len(self.guards) > 8:
            raise ValueError("折返点约束过多")
        seen = set()
        for j,kind,target,tolerance in self.guards:
            if (type(j) is not int or j not in CHAINS or j not in ids
                    or kind not in ("bend","bearing") or (j,kind) in seen
                    or not all(type(v) in (int,float) and np.isfinite(v) for v in (target,tolerance))
                    or not (-180 if kind=="bearing" else 0) <= target <= 180
                    or not 0 < tolerance < 180):
                raise ValueError("折返点约束无效")
            seen.add((j,kind))
        if self.paired and any((j+1 if j%2 else j-1,k) not in seen for j,k in seen):
            raise ValueError("双侧模板需要两侧对应的折返点约束")
        if self.phases and (not self.guards or len(self.phases)>8
                            or len(ids)!=(2 if self.paired else 1)):
            raise ValueError("阶段约束需要对应的折返点模板")
        keys = set()
        for j,leg,kind,target,slope,tol in self.phases:
            if (type(j) is not int or j not in CHAINS or j not in ids
                    or leg not in ("out","back") or kind not in ("bearing","bend")
                    or (j,leg,kind) in keys
                    or not all(type(v) in (int,float) and np.isfinite(v) for v in (target,slope,tol))
                    or not (-180 if kind=="bearing" else 0)<=target<=180
                    or abs(slope)>360 or not 0<tol<=90):
                raise ValueError("阶段约束参数无效")
            keys.add((j,leg,kind))
        if self.paired and any((j+1 if j%2 else j-1,l,k) not in keys for j,l,k in keys):
            raise ValueError("双侧阶段约束不完整")
        if self.basis not in ("body","distal","hinge","angle"):
            raise ValueError("未知的运动坐标系")
        if self.basis=="angle" and (self.driver is not None or "middle" not in self.checks
                or (self.paired and "sync" not in self.checks)
                or any((j,"bend") not in seen for j in ids)):
            raise ValueError("角度路径需要夹角、经过中段及对应的同步检查")
        if self.basis!="body" and ("path" not in self.checks or
                any((j,"bearing") not in seen or (j,leg,"bearing") not in keys
                    for j in ids for leg in ("out","back"))):
            raise ValueError("局部坐标模板缺少独立的方向约束")
        if len(self.axis)>17 or any(len(row)!=3 or type(row[0]) is not int or row[0] not in ids or not 0<row[0]<17
                or not all(type(x) in (int,float) and abs(x)<12 for x in row[1:])
                or abs(row[1]-row[2])<.10 for row in self.axis):
            raise ValueError("纵向参考值无效")
        if len({r[0] for r in self.axis})!=len(self.axis):
            raise ValueError("重复的纵向参考点")
        if self.axis_turn is not None and (type(self.axis_turn) not in (int,float)
                                          or not c.turn_exit<self.axis_turn<=1):
            raise ValueError("纵向阈值无效")
        if len(self.anchors)>17 or any(len(r)!=3 or type(r[0]) is not int or not 0<r[0]<17
                or not all(type(v) in (int,float) and abs(v)<12 for v in r[1:])
                or not .01<r[2]<1 for r in self.anchors):
            raise ValueError("静止参考点无效")
        if not all(k in OPTIONS for k in self.checks) or len(set(self.checks)) != len(self.checks):
            raise ValueError("未知或重复的约束")
        if self.driver is not None:
            if (len(self.driver) != 2 or not all(type(i) is int for i in self.driver)
                    or not 0 <= self.driver[0] < len(ids)//(2 if self.paired else 1)
                    or self.driver[1] not in (0,1)):
                raise ValueError("驱动坐标无效")
            row,axis = self.driver
            step = 2 if self.paired else 1
            if np.any(abs((p[-1]-p[0])[row*step:row*step+step,axis]) < .05):
                raise ValueError("驱动坐标位移不足")

    def export(self):
        return dict(version="sets-path-5" if self.basis=="angle" else "sets-path-4" if self.basis!="body" else "sets-path-3" if self.phases else "sets-path-2" if self.guards else "sets-path-1",
                    **({"basis":self.basis} if self.basis!="body" else {}),
                    **({"phases":self.phases} if self.phases else {}),
                    **({"guards":self.guards} if self.guards else {}), joints=self.joints.tolist(),
                    path=self.path.round(6).tolist(), radius=round(self.radius, 6),
                    limits=asdict(self.limits), cycles=self.cycles, paired=self.paired, checks=list(self.checks),
                    driver=None if self.driver is None else list(self.driver),trunk=self.trunk,facing=self.facing,
                    axis=self.axis,axis_turn=self.axis_turn,anchors=self.anchors,rectify=self.rectify)

    @classmethod
    def parse(cls, data):
        if not isinstance(data, dict) or data.get('version') not in ('sets-path-1','sets-path-2','sets-path-3','sets-path-4','sets-path-5'):
            raise ValueError("模板版本不匹配")
        allowed = {"sets-path-4":("distal","hinge"),"sets-path-5":("angle",)}.get(data["version"])
        if (allowed is None and "basis" in data) or (allowed and data.get("basis") not in allowed):
            raise ValueError("模板版本与坐标系不匹配")
        phases = data.get("phases",())
        if (not isinstance(phases,(list,tuple)) or len(phases)>8
                or bool(phases)!=(data["version"] in ("sets-path-3","sets-path-4","sets-path-5"))
                or any(not isinstance(r,(list,tuple)) or len(r)!=6 for r in phases)):
            raise ValueError("阶段约束与模板版本不匹配")
        guards = data.get("guards", ())
        if (not isinstance(guards,(list,tuple)) or len(guards)>8
                or bool(guards) != (data["version"]!="sets-path-1")
                or any(not isinstance(r,(list,tuple)) or len(r)!=4 for r in guards)):
            raise ValueError("模板版本和折返点约束不匹配")
        return cls(np.asarray(data["joints"]), np.asarray(data["path"], dtype=float),
                   float(data["radius"]), Limits(**data["limits"]), data["cycles"], data.get("paired",False),
                   tuple(data["checks"]), None if data.get("driver") is None else tuple(data["driver"]),
                   data.get("trunk"),data.get("facing",0),tuple(tuple(r) for r in data.get("axis",())),
                   data.get("axis_turn"),tuple(tuple(r) for r in data.get("anchors",())),
                   data.get("rectify",False),tuple(tuple(r) for r in guards),tuple(tuple(r) for r in phases),
                   data.get("basis","body"))


def reframe(s, ids, basis):
    """Express a distal segment in body axes or in the proximal segment's axes.

    Transform only a private projection sample. Raw landmarks still feed all
    geometric guards and perspective checks. Never infer a missing reference.
    """
    if basis=="body":
        return s
    xy,conf = s.xy.copy(),s.confidence.copy()
    for j in ids:
        a,b,c = CHAINS[j]
        u = s.xy[b]-s.xy[a]
        v = s.xy[c]-s.xy[b]
        length = math.hypot(*u)
        if (not (length>=.10 and math.hypot(*v)>=.10) or
                not (conf[a]>0 and conf[b]>0 and conf[c]>0)):
            xy[j],conf[j] = np.nan,0.
            continue
        conf[j] = min(conf[a],conf[b],conf[c])
        # A unit vector preserves signed rotation across the angle wrap. Only
        # the path loses projected length. Guards still see the original pose.
        if basis=="angle":
            v = v / math.hypot(*v)
        xy[j] = v if basis=="distal" else ((u[1]*v[0]-u[0]*v[1])/length, u.dot(v)/length)
    return replace(s,xy=xy,confidence=conf)


def view_terms(xy):
    """Approximate projective scale difference and skew from the torso quadrilateral."""
    left,right = xy[11,1]-xy[5,1],xy[12,1]-xy[6,1]
    if not (.5<left<4 and .5<right<4):
        return None
    return 2*(left-right)/(left+right),xy[6,1]-xy[5,1]


def rectify_xy(xy,k,q):
    # Undo dot products against non-orthogonal axes, then invert u=(x+k/4)/(1+k*x).
    # This only models motion in the torso plane. Never amplify a near-singularity.
    u,v = xy.T
    x = (u-q*v)/(1-q*q)
    y = (v-q*u)/(1-q*q)
    denom = 1-k*x
    safe = (denom>.6)&(denom<1.4)
    out = np.full_like(xy,np.nan)
    out[safe,0] = (x[safe]-.25*k)/denom[safe]
    out[safe,1] = y[safe]/denom[safe]
    return out


def paired_path(ids, path):
    """COCO odd/even joints are homologues, except the unpaired nose (0)."""
    if 0 in ids or len(ids)%2 or not np.all(ids[::2]%2) or not np.all(ids[::2]+1==ids[1::2]):
        return False
    v = path-path[0]
    a,b = v[:,::2]*[-1.,1.], v[:,1::2]
    return bool(np.linalg.norm(a-b) < .35*min(np.linalg.norm(a),np.linalg.norm(b))
                and min(np.linalg.norm(a[-1]),np.linalg.norm(b[-1])) > .12)


class Observation(NamedTuple):
    progress: float | None
    error: float | None
    support: float


class Projector:
    """Project on each segment using only observed joints. K=2 is the chord baseline."""
    def __init__(self, template):
        self.model = template
        self.ids = template.joints
        self.base = template.path[:-1]
        self.d = np.diff(template.path, axis=0)
        self.sq = (self.d ** 2).sum(axis=2)
        energy = ((template.path[-1] - template.path[0]) ** 2).sum(axis=1)
        self.share = energy / energy.sum()

    def __call__(self, sample):
        xy = sample.xy[self.ids]
        valid = np.isfinite(xy).all(axis=1) & (sample.confidence[self.ids] > 0)
        support = float(self.share @ valid)
        if support < self.model.limits.support:
            return Observation(None, None, support)
        weights = np.where(valid, sample.confidence[self.ids], 0.)
        delta = np.where(valid[:, None], xy, 0.) - self.base
        denom = self.sq @ weights
        dot = (delta * self.d).sum(axis=2) @ weights
        alpha = np.clip(dot / np.maximum(denom, 1e-12), 0., 1.)
        residual = delta - alpha[:, None, None] * self.d
        mse = (residual**2).sum(axis=2) @ weights / weights.sum()
        mse[denom < 1e-10] = np.inf
        j = int(mse.argmin())
        if not np.isfinite(mse[j]):
            return Observation(None, None, support)
        return Observation(float((j+alpha[j])/len(self.d)), float(np.sqrt(mse[j])), support)
