"""识别请求归一、点击目标解包和运行状态发布。"""

from __future__ import annotations

import cv2


class FrameworkOverrideMixin:
    """公开参数签名保留兼容，归一后的请求只传给下一层一次。"""

    def _recognition_request(self, arguments, *, single):
        """统一处理名字/别名和资源选择，其余参数保持对象身份和原值。"""
        request = {key: value for key, value in arguments.items()
                   if key not in ("self", "__class__")}
        alias = request.pop("feature")
        name = request.pop("feature_name")
        if single and alias is not None and name is not None:
            raise ValueError("只能提供 feature 或 feature_name 中的一个参数，不能同时提供两者")
        selected = name if name is not None else alias
        if selected is None or (not single and not selected):
            raise ValueError("必须提供 feature_name 或 feature 参数")
        request["feature_name"] = (
            [self.get_feature_by_resolution(item) for item in selected]
            if isinstance(selected, (list, tuple))
            else self.get_feature_by_resolution(selected))
        return request

    def find_feature(
        self, feature_name=None, threshold=0, box=None, frame=None,
        horizontal_variance=0, vertical_variance=0, use_gray_scale=False,
        x=-1, y=-1, to_x=-1, to_y=-1, width=-1, height=-1,
        canny_lower=0, canny_higher=0, frame_processor=None, template=None,
        mask_function=None, match_method=cv2.TM_CCOEFF_NORMED,
        screenshot=False, limit=0, target_height=0, feature=None,
    ):
        return super().find_feature(**self._recognition_request(locals(), single=False))

    def find_one(
        self, feature_name=None, threshold=0, box=None, frame=None,
        horizontal_variance=0, vertical_variance=0, use_gray_scale=False,
        canny_lower=0, canny_higher=0, frame_processor=None, template=None,
        mask_function=None, match_method=cv2.TM_CCOEFF_NORMED,
        screenshot=False, limit=1, target_height=0, feature=None,
    ):
        return super().find_one(**self._recognition_request(locals(), single=True))

    @staticmethod
    def _unwrap_target(value):
        """识别结果只解包数据，不触发点击或其它输入。"""
        if isinstance(value, list):
            return [getattr(item, "box", item) for item in value]
        return getattr(value, "box", value)

    def _click_request(self, target, kwargs):
        """位置目标和 box 关键字共用一条解包与空目标拒绝路径。"""
        resolved = self._unwrap_target(target)
        if "box" in kwargs:
            kwargs["box"] = self._unwrap_target(kwargs["box"])
        if resolved is None or ("box" in kwargs and kwargs["box"] is None):
            logger = getattr(self, "logger", None)
            if logger is not None:
                logger.warning("点击目标为空，已跳过")
            return None
        return resolved, kwargs

    def click(self, x=-1, *args, **kwargs):
        request = self._click_request(x, kwargs)
        if request is None:
            return False
        target, options = request
        return super().click(target, *args, **options)

    def click_box(self, box=None, *args, **kwargs):
        request = self._click_request(box, kwargs)
        if request is None:
            return False
        target, options = request
        return super().click_box(target, *args, **options)

    def info_set(self, key, value):
        """沿基类发布状态，保留账号后缀及星标清理兼容。"""
        account = getattr(self, "current_user", "")
        published_key = f"{key}({account[-4:]})" if account else key
        published_value = None if value is None else str(value).replace("⭐", "")
        return super().info_set(published_key, published_value)

    def notification(self, *args, **kwargs):
        """通知失败不打断任务。"""
        try:
            return super().notification(*args, **kwargs)
        except Exception as exc:
            logger = getattr(self, "logger", None)
            if logger is not None:
                logger.warning(f"notification dispatch ignored: {exc}")
            return False
