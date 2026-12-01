"""任务执行与导航的异常类型。"""
from __future__ import annotations


class TaskDisabledException(Exception):
    """任务被外部主动禁用或停止。"""
    pass


class WaitFailedException(Exception):
    """等待目标条件成立超时。"""
    pass


class CannotFindException(Exception):
    """未找到指定的视觉或特征元素。"""
    pass


class NavigationError(Exception):
    """位姿解算或航线规划异常。"""
    pass
