"""Local lesson and model configuration for the mirror."""
from dataclasses import replace
from pathlib import Path
from config import load_config
from motion_fit import train
from motion_guide import Guide
from motion_axis import AxisObserver
from exercises.learned import Counter
from motion_path import Sample, Template


class Lesson:
    def __init__(self):
        self.frames = None
        self.counter = None
        self.axis = None
        self.mode = "preview"
        self.joint = False
        self.guide = None

    def command(self, msg):
        op = msg.get('op')
        if op == 'teach':
            start_at = msg.get("start_at", 0.)
            if type(start_at) not in (float, int) or not 0 <= start_at < 1e10:
                raise ValueError("起势准备时间无效")
            self.guide = Guide(start_at) if msg.get("guided") is True else None
            self.joint = msg.get("joint") is True
            self.counter = self.axis = None
            self.mode, self.frames = "teach", []
        elif op == 'review' and self.mode == 'teach' and self.guide:
            result = self.guide.review(self.joint)
            if result is None:
                return dict(mode="teach",guide=self.guide.status())
            self.command({"op":"preview"})
            return result
        elif op == 'fit':
            if self.guide:
                raise ValueError("尚未通过整次回程和额外一次验证。"+self.guide.status()["hint"])
            frames, self.frames, self.mode = self.frames, None, "preview"
            if not frames:
                raise ValueError("还没有示范帧")
            model, stats = train(frames,joint=self.joint)
            return dict(mode=self.mode, template=model.export(), stats=stats)
        elif op == 'run':
            self.guide = None
            model = Template.parse(msg['template'])
            self.mode, self.frames, self.counter = "run", None, Counter(model)
            self.axis = AxisObserver(model)
        elif op == 'preview':
            self.guide = None
            self.mode, self.frames, self.counter = "preview", None, None
            self.axis = None
        else:
            raise ValueError("不支持的操作")
        return dict(mode=self.mode)

    def update(self, frame):
        s = Sample.from_pose(frame.pose, frame.subject_id)
        reply = dict(mode=self.mode, t=s.t, pose=frame.pose.to_dict()['keypoints'],
                     valid=frame.pose.valid, status=frame.pose.reason.value)
        if self.mode == "teach":
            if len(self.frames) >= 3000 or (self.frames and s.t-self.frames[0].t > 65):
                self.mode, self.frames = "preview", None
                raise ValueError("示范已超时，请重试")
            if not self.guide or s.t >= self.guide.start_at:
                self.frames.append(s)
            if self.guide:
                reply["guide"] = self.guide.update(s)
        elif self.mode == "run":
            readings = self.counter.update(s)
            readings["axis"] = self.axis.update(s)
            readings["deviation"] = readings.pop("error")
            reply.update(readings)
        return reply


def lab_config(weights=None,gpu=False):
    cfg = load_config()
    path = Path(weights or cfg.pose.model_path).resolve(strict=True)
    return replace(cfg,pose=replace(cfg.pose,model_path=path,
                   device="cuda:0" if gpu else "cpu",half=gpu))
