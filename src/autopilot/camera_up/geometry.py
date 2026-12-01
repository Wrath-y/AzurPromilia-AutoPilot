"""ROI到走廊的相似变换；只转换点/向量，原图标像素保持正立。"""
from __future__ import annotations

import math
import numpy as np


def _matrix(matrix):
    if np.asarray(matrix).dtype.kind == 'b':
        raise ValueError('变换不能是布尔值')
    value=np.asarray(matrix,dtype=np.float64)
    if value.shape!=(2,3) or not np.isfinite(value).all():
        raise ValueError('变换必须是有限2×3矩阵')
    return value


def freeze_matrix(matrix):
    value=_matrix(matrix)
    return tuple(tuple(float(x) for x in row) for row in value)


def validate_similarity(matrix):
    value=_matrix(matrix)
    linear=value[:,:2]
    scale=math.sqrt(float(np.sum(linear*linear))/2.)
    if scale<=1e-9 or np.linalg.det(linear)<=0:
        raise ValueError('退化或反射变换')
    if not np.allclose(linear.T@linear,np.eye(2)*scale*scale,rtol=1e-5,atol=1e-8):
        raise ValueError('变换含非均匀尺度或剪切')
    return scale, math.degrees(math.atan2(linear[1,0],linear[0,0]))


def transform_point(matrix,xy):
    value=_matrix(matrix)
    point=np.asarray(xy,dtype=np.float64)
    if point.shape!=(2,) or not np.isfinite(point).all():
        raise ValueError('点坐标必须有限二元')
    result=value[:,:2]@point+value[:,2]
    return float(result[0]),float(result[1])


def inverse_transform(matrix):
    value=_matrix(matrix)
    validate_similarity(value)
    linear=np.linalg.inv(value[:,:2])
    return freeze_matrix(np.column_stack((linear,-linear@value[:,2])))


def compose_transform(a,b):
    left,right=_matrix(a),_matrix(b)
    return freeze_matrix(np.column_stack((left[:,:2]@right[:,:2],
                                         left[:,:2]@right[:,2]+left[:,2])))


def pose_from_matrix(matrix,center,corridor):
    validate_similarity(matrix)
    value=_matrix(matrix)
    if not math.isfinite(corridor.scale) or corridor.scale<=0:
        raise ValueError('走廊尺度必须有限且为正')
    point=transform_point(value,center)
    position=tuple(map(float,corridor.to_world(*point)))
    if not all(math.isfinite(x) for x in position):
        raise ValueError('走廊坐标变换无效')
    up=value[:,:2]@np.array([0.,-1.])
    camera_yaw=math.degrees(math.atan2(-up[1],up[0]))%360.
    return position,camera_yaw


def character_world_yaw(camera_yaw,arrow_screen_yaw):
    if any(type(v) not in (int,float) or not math.isfinite(v) for v in (camera_yaw,arrow_screen_yaw)):
        raise ValueError('方向必须是有限原始数值')
    return (camera_yaw+arrow_screen_yaw-90.)%360.


def world_icon_offset(pixel_offset,camera_yaw,units_per_pixel):
    """图像右/下偏移→世界东/北偏移；camera_yaw是屏幕上方的世界方向。"""
    if not math.isfinite(units_per_pixel) or units_per_pixel<=0 or not math.isfinite(camera_yaw):
        raise ValueError('方向或尺度无效')
    x,y=map(float,pixel_offset)
    if not all(math.isfinite(v) for v in (x,y)):
        raise ValueError('像素偏移无效')
    angle=math.radians(camera_yaw)
    right,forward=x*units_per_pixel,-y*units_per_pixel
    return right*math.sin(angle)+forward*math.cos(angle), -right*math.cos(angle)+forward*math.sin(angle)
