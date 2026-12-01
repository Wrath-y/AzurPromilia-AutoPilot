"""后台试验的任务通道生命周期；默认前台路径不创建额外通道。"""
from __future__ import annotations

from src.autopilot import BACKGROUND_CONFIG_KEY
from src.core.capture import ScreenCapture
from src.interaction.background import BackgroundInteraction
from src.map.wasd_navigation import NavigationError


def lifecycle_allowed(task):
    try:
        return bool(task.enabled and not task.executor.paused
                    and not task.exit_event.is_set() and not task.executor.exit_event.is_set())
    except Exception:
        return False


class BoundBackgroundCapture(ScreenCapture):
    """只捕获绑定窗口的 WGC 源帧，不重找窗口或回退桌面 GDI。"""

    def __init__(self, interaction):
        self._bound_interaction = interaction
        super().__init__(hwnd=interaction.hwnd, backend='wgc')

    def ensure_hwnd(self):
        if not self._bound_interaction.can_input():
            raise NavigationError('后台截图目标失效、最小化或任务已停止')
        return self._bound_interaction.hwnd

    def capture_frame(self):
        self.ensure_hwnd()
        frame, stamp = super().capture_frame()
        self.ensure_hwnd()
        return frame, stamp


def install_background(task):
    # 清理失败的绑定不能通过关闭开关或改变配置绕过；保留原请求和所有权证据。
    if getattr(task, '_background_interaction', None) is not None:
        raise NavigationError('上次后台输入或截图清理未确认，不能重新开始')
    requested = task.config.get(BACKGROUND_CONFIG_KEY, False)
    if type(requested) is not bool:
        raise NavigationError('后台运行开关必须是布尔值')
    task._background_requested = requested
    if not requested:
        return
    if getattr(task, 'metadata_only', False):
        raise NavigationError('离线元数据任务不能创建后台通道')
    if task.config.get('巡航控制方式', '固定镜头 WASD') != '固定镜头 WASD':
        raise NavigationError('后台运行首版仅支持固定镜头 WASD')
    previous_input = getattr(task, '_interaction', None)
    previous_capture = getattr(task, '_capture', None)
    if previous_input is not None and previous_input.release_all() is False:
        raise NavigationError('原输入通道释放未确认，不能切换后台')
    if previous_capture is not None and previous_capture.close() is False:
        raise NavigationError('原截图通道关闭未确认，不能切换后台')
    interaction = BackgroundInteraction(task.get_game_hwnd(), lambda: lifecycle_allowed(task))
    # 先登记待清理对象，两个资源都创建成功后才切换活动通道。半初始化时
    # _interaction 不指向后台对象，输入门控仍拒绝；失败残留可由 close 重试。
    task._background_previous = (previous_input, previous_capture)
    task._background_interaction = interaction
    task._background_capture = None
    try:
        capture = BoundBackgroundCapture(interaction)
    except Exception as exc:
        try:
            cleaned = close_background(task)
        except Exception:
            # 即使清理/诊断本身异常，也不覆盖创建失败的根因或丢失引用。
            raise NavigationError('后台截图创建失败，清理未确认；禁止重新启动') from exc
        if not cleaned:
            raise NavigationError('后台截图创建失败，清理未确认；禁止重新启动') from exc
        raise
    task._background_capture = capture
    task._interaction = interaction
    task._capture = capture
    report = getattr(task, '_first_report', None)
    if isinstance(report, dict):
        report['background_input'] = interaction.status()
    task.info_set('输入通道', '后台窗口消息（实验，游戏接收待实测）')


def close_background(task):
    interaction = getattr(task, '_background_interaction', None)
    if interaction is None:
        task._background_requested = None
        return True
    errors = []
    try:
        released = interaction.release_all()
    except Exception as exc:
        released = False
        errors.append(f'输入释放：{exc}')
    try:
        capture = getattr(task, '_background_capture', None)
        closed = capture is None or capture.close()
    except Exception as exc:
        closed = False
        errors.append(f'截图关闭：{exc}')
    report = getattr(task, '_first_report', None)
    if isinstance(report, dict):
        report['background_input'] = interaction.status()
        report['background_input']['cleanup_confirmed'] = bool(released and closed)
        report['background_input']['cleanup_errors'] = errors
    if not released or not closed:
        return False
    previous_input, previous_capture = task._background_previous
    task._interaction = previous_input
    task._capture = previous_capture
    task._background_interaction = None
    task._background_capture = None
    task._background_previous = None
    task._background_requested = None
    return True
