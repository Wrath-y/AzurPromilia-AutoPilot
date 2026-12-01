import { spawnSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import path from 'node:path'
const root = fileURLToPath(new URL('../../', import.meta.url))
// 沿用tools/frontend.ps1选中的Node，不让嵌套npm.cmd切回系统旧Node。
const npmCli = process.env.npm_execpath
if (!npmCli) {
  console.error('请通过 npm run test:performance 启动，以复用当前兼容Node执行生产构建。')
  process.exit(1)
}
const build = spawnSync(process.execPath, [npmCli, 'run', 'build'], {
  cwd: path.join(root, 'frontend'),
  stdio: 'inherit',
})
if (build.error) console.error(build.error.message)
if (build.status !== 0) process.exit(build.status ?? 1)
const python = path.join(root, process.platform === 'win32' ? '.venv/Scripts/python.exe' : '.venv/bin/python')
const result = spawnSync(python, ['-B', path.join(root, 'tools/check_map_performance.py'), ...process.argv.slice(2)], {
  cwd: root,
  stdio: 'inherit',
})
if (result.error) console.error(result.error.message)
process.exit(result.status ?? 1)
