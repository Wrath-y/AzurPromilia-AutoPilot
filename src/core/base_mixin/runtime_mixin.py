"""现行任务需要的资源选择、客户区输入与后台通道保护。"""

from src.core.global_config_store import KEY_CONFIG_NAME, get_global_config
from src.interaction.mouse import (active_and_send_mouse_delta as send_mouse_delta,
                                   move_to_target_once as move_to_target_once_impl,
                                   smooth_drag)


# 资源键和制作宽度逐项登记；缺项不会按后缀猜测或扫描历史素材。
RESOURCE_CANDIDATES = {
    "char_button": ((1920, "char_button"),),
}


def _background_transport(task):
    """只识别明确安装的后台通道，不以动态属性推测输入能力。"""
    from src.interaction.background import BackgroundInteraction

    transport = getattr(task, "_background_interaction", None)
    return transport if isinstance(transport, BackgroundInteraction) else None


class RuntimeMixin:
    """只提供仍有消费者的输入及资源能力。"""

    BASE_WIDTH = 1920
    BASE_HEIGHT = 1080

    def normalize_pos(self, pos):
        """归一化客户区坐标转为像素。"""
        x, y = pos
        width = getattr(self, "width", self.BASE_WIDTH) or self.BASE_WIDTH
        height = getattr(self, "height", self.BASE_HEIGHT) or self.BASE_HEIGHT
        return round(x * width), round(y * height)

    def smooth_drag(self, start, end, duration=0.12):
        """物理拖动入口；后台拒绝，前台检查整段路径的 HUD 遮挡。"""
        if _background_transport(self) is not None:
            return False
        from src.interaction.input_regions import hud_path_blocked

        hwnd = self.get_game_hwnd()
        start, end = self.normalize_pos(start), self.normalize_pos(end)
        if hud_path_blocked(hwnd, start, end):
            return False
        return smooth_drag(hwnd, start, end, duration)

    def resolution_scale(self):
        width = getattr(self, "width", None) or self.BASE_WIDTH
        height = getattr(self, "height", None) or self.BASE_HEIGHT
        return min(width / self.BASE_WIDTH, height / self.BASE_HEIGHT)

    def scale_distance(self, value, minimum=1):
        return max(minimum, int(round(value * self.resolution_scale())))

    def get_feature_by_resolution(self, base_name):
        """选取制作宽度最接近当前画面的已登记资源，同距时优先较低宽度。

        此选择只返回识别资源键，不授予任何分辨率的导航或输入许可。
        """
        candidates = RESOURCE_CANDIDATES.get(base_name)
        if not candidates:
            raise AttributeError(f"未找到任何可用资源: {base_name}")
        width = getattr(self, "width", None) or self.BASE_WIDTH
        return min(candidates, key=lambda item: (abs(item[0] - width), item[0]))[1]

    def click_at(self, x=-1, y=-1, alt=False, activate=False, after_sleep=0):
        """客户区像素点击；后台消息通道拒绝 Alt，不激活或物理点击。"""
        transport = _background_transport(self)
        if transport is not None and alt:
            return False
        if x < 0 or y < 0:
            x = round(self.width * 0.5)
            y = round(self.height * 0.5)
        if transport is not None:
            if not transport.click(x, y):
                return False
            if after_sleep > 0:
                self.sleep(after_sleep)
            return True

        from src.interaction.input_regions import hud_path_blocked
        from src.interaction.mouse import native_click, run_at_window_pos

        hwnd = self.get_game_hwnd()
        if hud_path_blocked(hwnd, (x, y)):
            return False
        if activate:
            if self.active_and_send_mouse_delta(0, 0, activate=True, only_activate=True) is False:
                return False
            self.sleep(0.1)

        if alt:
            if self.send_key_down("alt") is False:
                return False
            try:
                self.sleep(0.5)
                if hud_path_blocked(hwnd, (x, y)):
                    return False
                run_at_window_pos(hwnd, native_click, x, y)
            finally:
                self.send_key_up("alt")
        else:
            if hud_path_blocked(hwnd, (x, y)):
                return False
            run_at_window_pos(hwnd, native_click, x, y)

        if after_sleep > 0:
            self.sleep(after_sleep)

    def click_at_box(self, box, relative_x=0.5, relative_y=0.5, alt=False,
                     activate=True, after_sleep=0):
        if isinstance(box, list):
            box = box[0]
        x, y = box.relative_with_variance(relative_x, relative_y)
        return self.click_at(x, y, alt=alt, activate=activate, after_sleep=after_sleep)

    def _account_key_config(self):
        """全局键位叠加账号覆盖；只接受全局表中已有的配置名。"""
        root = getattr(self, "_config_root", None)
        kwargs = {"data_root": root} if root is not None else {}
        effective = dict(get_global_config(KEY_CONFIG_NAME, **kwargs))
        apply_override = getattr(self, "_account_override_for", None)
        overrides = apply_override(KEY_CONFIG_NAME) if callable(apply_override) else {}
        for name, replacement in overrides.items():
            if name in effective:
                effective[name] = self._coerce_override_value(effective[name], replacement)
        return effective

    def screen_center(self):
        return int(self.width / 2), int(self.height / 2)

    def move_to_target_once(self, ocr_obj, max_step=100, min_step=20,
                            slow_radius=200, deadzone=4):
        """朝 OCR 目标推进一小步；后台拒绝物理相对位移。"""
        if _background_transport(self) is not None:
            return False
        scaled = self.scale_distance
        return move_to_target_once_impl(
            self.get_game_hwnd(), ocr_obj, self.screen_center,
            max_step=scaled(max_step),
            min_step=min(scaled(max_step), scaled(min_step)),
            slow_radius=scaled(slow_radius), deadzone=scaled(deadzone))

    def active_and_send_mouse_delta(self, dx=1, dy=1, activate=True, only_activate=False,
                                    delay=0.02, steps=3):
        """前台相对位移入口；后台连 only_activate 也明确拒绝。"""
        if _background_transport(self) is not None:
            return False
        return send_mouse_delta(self.get_game_hwnd(), dx, dy, activate, only_activate, delay, steps)
