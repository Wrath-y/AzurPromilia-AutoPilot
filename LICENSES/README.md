# 第三方许可原文

本目录保留与当前依赖锁或明确制品版本对应的许可/通知原文，未改写其中版权、条件或免责声明。collection-manifest.json记录每份文本哈希、组件版本、收集范围与已知缺项；135项锁内组件之外另列6类原生组件证据，不混入锁内数量，也不表示完整SBOM或合规审核完成。

当前清单共190份文本（含保留路径别名及版本对应原始通知）。新增CPython 3.12.10的基础安装LICENSE、WebView2 SDK 1.0.3856.49官方NuGet的LICENSE/NOTICE、OpenSSL 3.0.16固定标签的LICENSE/AUTHORS。CPython DLL与基础安装哈希相同；五份WebView2 SDK DLL与NuGet成员完全相同；OpenSSL仅证明二进制报告版本与标签对应，精确构建来源仍待核。已有GEOS/FFmpeg许可已关联旧制品，但对应源码及交付安排未因此完成。所有原生条目保持`redistribution_approved=false`。

两项仍待核：proxy_tools 0.1.0的sdist与安装包没有正文，现已原样保留内容对应历史提交的BSD文本；发布包MIT元数据、源码BSD声明与正文存在冲突，且正文含占位符/异常拼接，不擅改或宣称已澄清。react-remove-scroll-bar 2.3.8发布包无正文，npm gitHead在声明仓库无法解析；找到的MIT文本是发布后补入，未作为2.3.8的准确正文收录。版本证据见collection-manifest及docs/THIRD_PARTY.md。

原始项目LICENSE为GNU官方AGPL v3英文正文，来源https://www.gnu.org/licenses/agpl-3.0.txt，34523字节，SHA-256：0d96a4ff68ad6d4b6f1f30f713b18d5184912ba8dd389f86aa7710db079abcb0。项目代码选择AGPL-3.0-only不修改FSF许可原文。

当前目录只收录实际第三方组件的许可与版本证据。退役能力的参考材料已移出当前源码树；当前实现与验证范围见[审查记录](../docs/SOURCE_REVIEW_RECORD.md)。

素材、游戏图像、模型与用户数据不在项目代码授权范围内；最终源码和制品公开前按docs/GITHUB_RELEASE_CHECKLIST.md核对。collect_license_notices.py只收集已有文本、不联网或替第三方清权。
