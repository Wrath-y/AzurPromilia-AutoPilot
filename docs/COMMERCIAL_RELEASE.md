# 发布工程与权利边界

当前为开发Alpha，无公开Release。`release-policy.json`与`docs/release-approvals.json`保持未批准；不得通过编辑批准、替换名称或添加LICENSE制造放行。

## 工程检查

- `tools/check_offline.py --pattern <单测试文件> --memory-mb 768`：临时目录、输入/网络副作用守卫、逐文件新进程。只证明指定范围，不证明实机、最终制品或权利。
- `tools/check_release.py`：精确白名单与工程staging检查。显式刷新器备份原策略后更新工程身份；默认检查仍只读，新增/变化/缺失会失败。工程通过不改变未批准状态，旧制品不能代验当前源码。
- `tools/verify_project_licenses.py`：项目许可及已收集第三方原文hash；不是最终EXE完整SBOM。
- staging/构建只新建输出，拒绝覆盖已有用户数据；最终副本与manifest须再次核对。

## 放行前必须确认

1. 所发源码、脚本、模型及资源的真实来源和适用许可；来源存疑内容不进入候选。
2. AGPL版本对应源码可获取，所含LGPL/原生子组件依实际版本处理对应源码、修改通知及替换/重链接等义务。
3. 游戏图像、网站地图/点位、logo、截图模板、OCR权重与字典分别核准。代码许可不授予素材权利。
4. 最终EXE/安装器对应源码、版本、构建环境、文件hash、组件清单和完整通知一致；普通Windows/CPU和支持矩阵有实际证据。
5. 上传、公开、Release各自获得用户明确授权；首次私有备份不延伸为后续任意推送授权。

本地审批记录即使有hash也不是权利人授权认证。保留真实第三方版权原文；不要伪造作者、许可正文或购买记录。具体缺项见[第三方](THIRD_PARTY.md)和[发布检查](GITHUB_RELEASE_CHECKLIST.md)。
