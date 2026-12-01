"""按住一组按键指定时长后松开（移动 / 冲刺等持续输入用）。"""

import time


def move_keys(self, keys, duration):
    """按住 ``keys`` 共 ``duration`` 秒，随后全部松开。

    ``self`` 需提供 ``send_key_down`` / ``send_key_up``（任务基座注入）。

    Args:
        keys: 单键（``"w"``）或键序列（``"wa"`` / ``["w", "a"]``）。
        duration: 按住时长（秒）。
    """
    if isinstance(keys, str):
        keys = list(keys)

    try:
        for key in keys:
            self.send_key_down(key)
        time.sleep(duration)
    finally:
        # 异常路径同样保证松键，避免按键卡在按下状态
        for key in keys:
            self.send_key_up(key)
