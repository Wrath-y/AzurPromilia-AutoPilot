"""地图获取与导入的统一入口（MapSource 抽象）。

现状（2026-11-13，长期策略见 ``MAP_POLICY.md``）：

* 当前地图/图标参考页为用户提供的 https://ap-map.csxylic.com/，非官方来源。
* 来源引用不代表获得再分发许可；发布版底图仍由用户自行获取后导入。
* 程序只做两件事：**指路**（打开来源页，用户自己下载）与**导入**
  （校验用户选的文件并拷进地图目录）。程序不代下、不内置下载直链。

将来《蓝色星原：旅谣》官方提供地图服务后，只需新增一个
:class:`OfficialMapSource` 并切换 :data:`DEFAULT_SOURCE`，
其余代码（扫描任务 / 工作台 / 航线 / 记录）零改动。
"""

from __future__ import annotations

import shutil
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable
from urllib.parse import urlsplit

from src.map.map_data import default_map_dir, load_map, MapDataError

# ── 来源页（只指路；用户自己在浏览器里下载）────────────────

AP_MAP_HOME = "https://ap-map.csxylic.com/"

#: 仅列出用户提供的页面，不猜测地图子页或素材下载直链。
AP_MAP_PAGES: dict[str, str] = {
    "地图与图标参考页（自行核实使用权限）": AP_MAP_HOME,
}

# 兼容既有 API 和包入口的导入名；值仅表示当前指路页，不是历史素材来源证明。
BWIKI_HOME = AP_MAP_HOME
BWIKI_MAP_PAGES = AP_MAP_PAGES


@dataclass
class MapSourceEntry:
    """可获取的一张地图。"""

    name: str
    page_url: str = ""
    size_hint: str = ""
    note: str = ""


@dataclass
class ImportResult:
    """一次导入操作的结果。"""

    imported: list[str] = field(default_factory=list)   # 成功导入的地图名
    copied: list[str] = field(default_factory=list)     # 实际拷入的文件名
    errors: list[str] = field(default_factory=list)     # 逐条错误（面向用户）

    @property
    def ok(self) -> bool:
        return bool(self.copied) and not self.errors


class MapSource:
    """地图来源抽象：列出条目、打开来源页、导入文件。

    子类只需覆写需要的能力；默认实现面向"本地目录 + 指路"。
    """

    #: 界面展示用的来源名
    label = "本地获取"

    def list_available(self) -> list[MapSourceEntry]:
        """列出可获取的地图条目（将来官方 provider 从接口拉取）。"""
        return []

    def open_download_page(self, entry: MapSourceEntry | None = None) -> bool:
        """打开来源页让用户自行获取。返回是否成功唤起浏览器。"""
        url = entry.page_url if entry else AP_MAP_HOME
        if not isinstance(url, str) or not url or any(ord(char) <= 32 for char in url) or '\\' in url:
            return False
        try:
            parsed = urlsplit(url)
            if (parsed.scheme != 'https' or parsed.hostname != 'ap-map.csxylic.com'
                    or parsed.username is not None or parsed.password is not None
                    or parsed.port not in (None, 443)):
                return False
            return bool(webbrowser.open(url))
        except Exception:
            return False

    # ── 导入 ────────────────────────────────────────────

    def import_files(self, paths: Iterable[str | Path],
                     target_dir: Path | None = None) -> ImportResult:
        """把用户选中的文件导入地图目录。

        传入 JSON 时按地图定义校验（``load_map``），通过后连同它引用的
        底图一起拷入；传入图片时作为素材直接拷入。同一文件（按目标名）
        只拷一次——用户同时勾选 JSON 和它引用的底图不会重复拷贝。
        """
        target = Path(target_dir) if target_dir else default_map_dir()
        result = ImportResult()
        try:
            target.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            result.errors.append(f'无法创建地图目录：{target}（{exc}）')
            return result
        copied_names: set[str] = set()

        for raw in paths:
            source = Path(raw)
            if not source.exists():
                result.errors.append(f"文件不存在：{source}")
                continue
            suffix = source.suffix.lower()
            try:
                if suffix == ".json":
                    self._import_json(source, target, result, copied_names)
                elif suffix in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
                    self._copy_into(source, target, result, copied_names)
                else:
                    result.errors.append(f"不支持的文件类型：{source.name}")
            except Exception as exc:  # noqa: BLE001 - 汇总给用户看
                result.errors.append(f"{source.name}：{exc}")

        return result

    @staticmethod
    def _validate_image(source: Path) -> None:
        """读取元信息并校验文件结构，不把 PNG 签名当成有效底图。"""
        from PIL import Image
        try:
            with Image.open(source) as image:
                if min(image.size) <= 0:
                    raise ValueError('图片尺寸必须为正')
                image.verify()
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
            raise MapDataError(f'底图文件损坏或格式非法：{source.name}（{exc}）') from exc

    @staticmethod
    def _copy_into(source: Path, target: Path, result: ImportResult,
                   copied_names: set[str] | None = None, relative_name: str | None = None) -> Path | None:
        """拷贝到目标目录；保留 JSON 内的子目录引用，拒绝目标符号链接越界。"""
        name = (relative_name or source.name).replace('\\', '/')
        if copied_names is not None and name in copied_names:
            return None
        destination = target / name
        if not destination.resolve().is_relative_to(target.resolve()):
            raise MapDataError('导入目标不能越出地图目录')
        if relative_name is not None or source.suffix.lower() in ('.png', '.jpg', '.jpeg', '.webp', '.bmp'):
            MapSource._validate_image(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)
        result.copied.append(name)
        if copied_names is not None:
            copied_names.add(name)
        return destination

    def _import_json(self, source: Path, target: Path, result: ImportResult,
                     copied_names: set[str] | None = None) -> None:
        """校验 JSON 地图定义，并把 JSON + 其底图一起拷入。"""
        try:
            world_map = load_map(source)
        except MapDataError as exc:
            result.errors.append(f"{source.name} 不是合法地图定义：{exc}")
            return

        # 底图：定义里 base_image 与 JSON 同目录时一并拷贝
        if world_map.base_image:
            image_path = world_map.base_image_path
            if image_path is not None:
                self._copy_into(image_path, target, result, copied_names,
                                relative_name=world_map.base_image)
            else:
                result.errors.append(
                    f"{source.name} 引用的底图不存在：{world_map.base_image}"
                    "（可单独选择该图片再导入一次）")

        self._copy_into(source, target, result, copied_names)
        result.imported.append(world_map.name)


class LocalFolderSource(MapSource):
    """本地目录来源：开发期 / 用户已自行放好文件的场景。"""

    label = "本地目录"

    def list_available(self) -> list[MapSourceEntry]:
        directory = default_map_dir()
        if not directory.exists():
            return []
        return [MapSourceEntry(name=path.stem, note=str(path))
                for path in sorted(directory.glob("*.json"))]


class APMapGuideSource(MapSource):
    """用户提供的第三方地图/图标参考页；仅手动打开，不自动请求。

    用户自行核实使用权限、获取素材并导入；引用不代表再分发授权。
    """

    label = "AP 地图参考（自行获取）"

    def list_available(self) -> list[MapSourceEntry]:
        return [MapSourceEntry(name=name, page_url=url,
                               note="自行核实使用权限并获取文件，然后回来点「导入地图」")
                for name, url in AP_MAP_PAGES.items()]


class BundledJsonSource(LocalFolderSource):
    """发布版形态：JSON 定义随包、底图用户自备（预留，暂与原目录一致）。"""

    label = "随包定义"


#: 当前默认来源。将来官方地图服务上线后：
#: ``DEFAULT_SOURCE = OfficialMapSource()``（只改这一行）。
DEFAULT_SOURCE: MapSource = APMapGuideSource()


def source_for(label: str) -> MapSource:
    """按名称取来源实例（未知名称回落到默认来源）。"""
    for cls in (APMapGuideSource, LocalFolderSource, BundledJsonSource):
        if cls.label == label:
            return cls()
    return DEFAULT_SOURCE


__all__ = [
    "AP_MAP_HOME",
    "AP_MAP_PAGES",
    "APMapGuideSource",
    "BWIKI_HOME",
    "BWIKI_MAP_PAGES",
    "BundledJsonSource",
    "DEFAULT_SOURCE",
    "ImportResult",
    "LocalFolderSource",
    "MapSource",
    "MapSourceEntry",
    "source_for",
]


def _self_check() -> None:  # pragma: no cover - 手动自检用
    src = DEFAULT_SOURCE
    print("source:", src.label)
    for entry in src.list_available():
        print("  -", entry.name, entry.page_url or entry.note)
    print("json 导入样例:", [e.name for e in LocalFolderSource().list_available()][:3])


if __name__ == "__main__":  # pragma: no cover
    _self_check()
