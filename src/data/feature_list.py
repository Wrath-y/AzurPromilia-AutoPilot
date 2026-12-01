"""界面特征名单：模板匹配（find_feature / find_one）使用的特征键。

键名用于模板查找；新增或改名时需要同步更新独立制作的资源及其标注。
资源缺失时返回未匹配，不从历史图集自动补齐。
"""

from enum import Enum


class FeatureList(str, Enum):
    """全部可匹配的界面特征（值即资源键）。"""

    # ── 主界面与菜单 ──
    char_button = 'char_button'

    # ── 特殊奇波（本任务核心识别目标）──
