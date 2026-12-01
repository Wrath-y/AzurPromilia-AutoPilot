"""只读旋转帧的图标几何诊断；不生成正式发现或可信坐标。"""
from __future__ import annotations

import math

from ..geometry import crop_minimap
from ..localizer import QUERY_HALF
from .geometry import transform_point


def icon_evidence(frame, identity, fix, corridor, *, units_per_meter, radius_m=60.):
    """识别使用原图；仅同帧变换可转换中心，位置始终标为未标定推测。"""
    from src.image.minimap_special_icon import (detect_egg_minimap, detect_special_minimap,
        minimap_icon_geometry, minimap_icon_edge_clamped)
    roi=crop_minimap(frame,QUERY_HALF)
    if roi is None:
        return []
    center,pixel_radius=minimap_icon_geometry(frame.shape[1],frame.shape[0])
    observations=[('egg',e[0]) for e in detect_egg_minimap(frame,world_visible=True)]
    observations += [('special_candidate',e.center) for e in detect_special_minimap(frame,world_visible=True)]
    items=[]
    from .localizer import _frame_digest
    valid=(fix.accepted and fix.identity==identity and fix.matrix is not None and fix.camera_yaw is not None
           and fix.diagnostics.get('frame_sha256')==_frame_digest(frame))
    for kind,xy in observations[:64]:
        offset=(float(xy[0])-center[0],float(xy[1])-center[1])
        edge=minimap_icon_edge_clamped(offset,scale=frame.shape[0]/1080.)
        apparent=math.hypot(*offset)/pixel_radius*radius_m
        row=dict(kind=kind,source=identity.to_dict(),screen_center=list(xy),raw_pixel_offset=list(offset),
                 edge_clamped=edge,north_up=False,coordinate_allowed=False,
                 estimated_position=None,world_bearing_deg=None,reason='rotation_unavailable')
        if valid:
            normalized=(roi.center[0]+offset[0]/roi.scale,roi.center[1]+offset[1]/roi.scale)
            target=corridor.to_world(*transform_point(fix.matrix,normalized))
            delta=(target[0]-fix.position[0],target[1]-fix.position[1])
            row.update(world_bearing_deg=math.degrees(math.atan2(delta[0],delta[1]))%360.,
                       reason='edge_bearing_only' if edge else 'outside_trusted_radius' if apparent>45. else 'absolute_position_uncalibrated',
                       rotation_source=fix.method,rotation_captured_at=identity.captured_at,
                       angle_sigma=fix.angle_sigma)
            if not edge and apparent<=45.:
                row['estimated_position']=list(target)
                angular=math.hypot(*delta)*math.radians(fix.angle_sigma or 0.)
                row['geometry_sigma_units']=math.hypot(fix.position_sigma or 0.,angular)
        items.append(row)
    return items
