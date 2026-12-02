# 第三方组件

项目代码为AGPL-3.0-only，正文与范围见根目录LICENSE、NOTICE、LICENSE_SCOPE.md；不覆盖游戏图像或第三方权重。

`LICENSES/collection-manifest.json`登记135个锁内组件、190份许可/通知文本及路径别名，另以`native_components`关联6类原生组件的制品身份与许可边界。保留原版权、条款、编码和hash；`tools/verify_project_licenses.py`可核验原文及已登记引用，但不会执行DLL或证明二进制构建来源。这不是最终EXE的完整SBOM或发布批准。

| 组件 | 注意事项 |
|---|---|
| React、Zustand、TanStack Query、Radix UI、FastAPI | MIT，保原通知 |
| Leaflet / Lucide | BSD-2-Clause / ISC |
| pywebview、Starlette、Uvicorn | BSD-3-Clause；WebView2 SDK和.NET单列 |
| pythonnet / clr_loader | 以已收集原文和实际制品为准 |
| OpenVINO / NumPy | 外层许可不替代oneTBB、oneDNN、OpenBLAS等通知 |
| OpenCV / Pillow | 原生编解码及FFmpeg等嵌入组件另核；FFmpeg4.4.6固定wrapper/source构建链已绑定，源码/重链接交付仍待核 |
| pynput | LGPLv3，不误写MIT；按实际交付满足义务 |
| pywin32 | 各子模块原文分别保留 |
| Shapely / GEOS（旧package-11已实际包含） | BSD外层与GEOS LGPL分别处理；GEOS3.13.1源码包、Shapely构建脚本和制品RECORD已绑定，但最终重链接/源码交付仍待核 |

PySide6/shiboken不是当前运行依赖；构建/测试依赖不自动进入产品。PyInstaller bootloader例外依原COPYING。

## 原生组件版本证据

本次仅核旧package-11的17个文件，均与其manifest匹配，不能代验未来新包。证据在`out/source-native-evidence-wghg03a3/`，没有加载DLL或执行EXE。

| 组件 | 已绑定证据 | 尚未完成 |
|---|---|---|
| CPython 3.12.10 | python312.dll与基础安装同哈希，原始LICENSE已收录，含历史及Windows附加条款 | 新制品身份重绑及内含子组件分别核对 |
| WebView2 SDK 1.0.3856.49 | Core、WinForms、三架构Loader与官方同版NuGet成员完全匹配；包内LICENSE/NOTICE已收录 | 最终包携带通知；系统WebView2 Runtime版本/条款不在此证据范围 |
| OpenSSL 3.0.16 | libcrypto/libssl与基础Python同文件，PE版本对应固定标签`fa1e5dfb142bb1c26c3c38a10aafa7a095df52e5`；LICENSE/AUTHORS已收录 | 二进制精确构建、补丁与适用通知仍待核，不能把标签当完整构建来源 |
| GEOS 3.13.1 / CAPI 1.19.2 | 锁定Shapely 2.1.2 Windows wheel与uv.lock一致，GEOS DLL和旧制品逐字节相同；固定发布脚本指向3.13.1，两官方源站源码包SHA256相同 | 源码包已本地归档，最终提供给接收者、适用共享库替换安排及新包验证尚未完成 |
| FFmpeg 4.4.6 | 锁定OpenCV 4.12.0.88 wheel、固定上游wrapper DLL和旧制品逐字节相同；官方源码commit直接承接二进制commit，六份源码/构建归档通过Git blob与SHA256核验 | 本地归档未向接收者交付；wrapper内静态链接的库需按实际组合确认重建/替换材料，未执行构建或替换实验 |
| MSVC/MFC多版本 | 五份运行库可绑定Python或wheel来源，顶层MSVCP原安装来源未锁定；四份官方Runtime/VS产品条款仅存审计参考 | Runtime安装使用权不等于再分发权；须确定实际来源对应的产品分发条款及下游履行，不按每DLL build索取单独EULA |

## 构建来源与实际交付

证据在`out/native-build-evidence-m9b5gzax/`，所有归档仅只读检查，未执行下载代码。FFmpeg二进制提交为`ea9240e39bc0d6a69d2b1f0ba4513bdc7612a41e`，源码提交`0d945ea464a6eb9cdd26ea95b6fd1f691a6f13f2`以它为唯一父提交。已取得FFmpeg、libvpx、AOM、OpenH264接口头、OpenCV videoio wrapper及构建脚本六份官方归档，并验证固定tree中的Git blob及SHA256。脚本包的提交`f4805e0abeb02181961f2aae128c3409e5675c9d`是二进制提交的父提交，六份关键脚本与该构建链一致。

Shapely发布提交`5fb639d1056888d135fe56bfaf750c9648addeec`固定GEOS3.13.1并使用共享库构建及delvewheel打包；GEOS源码包SHA256为`df2c50503295f325e7c8d7b783aca8ba4773919cde984193850cf9e361dfd28c`，OSGeo下载源与官方Release相同。脚本可能复用缓存且没有固定所有工具版本，未进行本地重建，不宣称已得到可重复生成的相同二进制。

现有LGPL 2.1原文区分库本体的对应源码提供（第4条）与组合程序的第6条选择，包括适当共享库机制。本地存档、上游链接和目录中存在DLL，均不能单独当作最终接收者已获材料或修改兼容性已经验证；也不能把逐字节重建当作所有场景统一的许可条件。发布前需按最终交付方式落实通知、源码访问和适用替换/重链接安排。

微软官方参考文件与REDIST清单已保存，但未纳入“实际已适用的许可”原文集合。Runtime终端许可与Visual Studio产品Distributable Code条件不同；当前短链指向新版本，不能倒推旧文件的适用许可。没有联系微软或依赖维护者，也没有作出书面源码提供承诺。

## 本地源码材料候选

`out/opencv-source-retry-1lol03ln/APAP-Native-Source-Review-v2.zip`为新版`local-review-only`候选，保留旧候选不覆盖。共9份源码归档（GEOS、Shapely、FFmpeg六份及完整OpenCV官方导出ZIP），另列67份源码原始通知、4份随包通知、构建依据、导出规则、精确manifest及离线校验器。候选内`README.md`和`REPLACEMENT_REVIEW.md`区分文件完整性、组件重建、运行替换和实际交付状态。

此前下载缺项已解除：OpenCV固定提交`e9f1da7e8e977a65b8bf8fe7ea8b92eef9171f19`官方ZIP完整取得，100783190字节，SHA256 `b96108d0a37a3ca3458c2464adf4ffe3e4f1a4647328fb10d830bbc67c7537c9`。全部9264条目CRC通过；与已有官方Git树证据核对，7542个文件字节相同、69项仅按固定.gitattributes转CRLF、30个.git管理文件按export-ignore省略，没有未解释差异。必需core/imgproc/videoio与plugin_ffmpeg构建文件存在；这不是逐字节Git工作树快照或构建成功证明。

GEOS需要两DLL与Shapely扩展导入名及ABI一致；FFmpeg/libvpx/AOM静态链接于wrapper，旁置avcodec DLL不等于修改生效。新版候选`missing_inputs=[]`仅表示本批已列明的归档都已收集，`source_delivery_complete=false`、构建/替换/发布状态仍为false；工具链及可选下载闭包、重建和运行替换尚未验证，仍未向外部接收者交付。

## 未完成

- `proxy_tools 0.1.0`：PyPI锁定sdist哈希与本地一致；源码、setup和README与历史提交`70b751ef5e0647d974506fd5871903711b5e1811`逐字节匹配。其[LICENSE.txt](https://raw.githubusercontent.com/jtushman/proxy_tools/70b751ef5e0647d974506fd5871903711b5e1811/LICENSE.txt)已原样收录；同许可blob和源码在发布前提交`f82ae43524fd6d9917b0e9490c7d0394dff8d155`已存在。但包元数据MIT、源码BSD、正文条款不一致，原文含占位符和异常拼接。保留原文不等于适用许可已澄清，`pending`继续保留。
- `react-remove-scroll-bar 2.3.8`：锁与npm发布tarball完整性匹配，但包无正文；npm的gitHead `b3b1287aad81def2e2ae707274b74531b61ddbaf`在声明仓库未找到。提交`7301c160fda44cb8cf2b9fdfde61efad35736196`的MIT正文于2025-05-21后补，晚于2.3.8发布，未证实版本关联，因此未冒充该版正文。仍需准确关联证据、权利方澄清，或单独评估替换依赖。后补文本仅存本地审计输出。
- 最终原生组件版本、对应源码、修改通知与替换/重链接要求仍待按制品核对。
- 模型、logo和游戏资源权利独立，见[素材来源](ASSET_SOURCES.md)。

源码审查、名称清理和测试通过均不构成权利放行；[发布检查](GITHUB_RELEASE_CHECKLIST.md)仍未完成。
