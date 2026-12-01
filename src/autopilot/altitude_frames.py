"""录制航线升降节点的连续原像素诊断；不采屏、不调用识别、不参与导航。"""
from base64 import b64encode
from collections import deque
import math

from .geometry import crop_minimap
from .arrow import ROI_HALF


class AltitudeFrameWindow:
    """失败时输出动作前、动作后起步、动作后末段三个短窗。仅 1080p 原 ROI。"""
    def __init__(self):
        self.cursor = None
        self.last_sequence = -1
        self.last_stamp = -math.inf
        self.approach = deque(maxlen=12)
        self.first_after = []
        self.last_after = deque(maxlen=12)

    def observe(self, frame, *, stamp, sequence, action_cursor, phase, reading):
        if (phase not in ('approach', 'resume') or type(action_cursor) is not int or action_cursor < 0
                or type(sequence) is not int or sequence <= self.last_sequence or not math.isfinite(stamp)
                or stamp <= self.last_stamp or reading is None or getattr(frame, 'shape', ()) != (1080, 1920, 3)):
            return
        crop = crop_minimap(frame, ROI_HALF)
        if crop is None:
            return
        if action_cursor != self.cursor:
            self.cursor = action_cursor
            self.approach.clear(); self.first_after.clear(); self.last_after.clear()
        self.last_sequence, self.last_stamp = sequence, stamp
        row = (sequence, stamp, reading, crop.image.tobytes())
        if phase == 'approach':
            self.approach.append(row)
        else:
            if len(self.first_after) < 12:
                self.first_after.append(row)
            self.last_after.append(row)

    def evidence(self):
        def encode(records):
            return [dict(frame_id=n, captured_at=t, arrow=a.to_dict(), bgr=b64encode(raw).decode('ascii'))
                    for n,t,a,raw in records]
        seen = {row[0] for row in self.first_after}
        return dict(action_cursor=self.cursor, clock='perf_counter', format='raw_bgr8_base64',
                    roi_xyxy=[144-ROI_HALF, 123-ROI_HALF, 145+ROI_HALF, 124+ROI_HALF],
                    approach=encode(self.approach), resume_start=encode(self.first_after),
                    resume_tail=encode(row for row in self.last_after if row[0] not in seen))
