// 只在显式运行时提供静态合成夹具；构建留内存，不启动应用或引擎。
import { createServer } from 'node:http'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { build } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

const root = fileURLToPath(new URL('../', import.meta.url))
const result = await build({ root, configFile: false,
  resolve: { alias: { '@': resolve(root, 'src') } }, plugins: [react(), tailwindcss()],
  define: { 'import.meta.env.DEV': 'true' },
  build: { write: false, minify: false, cssCodeSplit: false, rollupOptions: {
    input: resolve(root, 'scripts/manual-pose-fixture.jsx'),
    output: { inlineDynamicImports: true, entryFileNames: 'fixture.js', assetFileNames: '[name][extname]' },
  } } })
const assets = new Map(result.output.map(item => [item.fileName, item.type === 'chunk' ? item.code : item.source]))
if (process.argv.includes('--build-only')) {
  console.log('常驻坐标实际组件夹具已构建；未启动服务。')
} else {
  const styles = [...assets.keys()].filter(name => name.endsWith('.css')).map(name => `<link rel="stylesheet" href="/${name}">`).join('')
  const server = createServer((req, res) => {
    const path = new URL(req.url, 'http://127.0.0.1').pathname
    res.setHeader('Cache-Control', 'no-store')
    if (req.method !== 'GET') { res.statusCode = 405; res.end('静态隔离夹具'); return }
    if (path === '/') {
      res.setHeader('Content-Type', 'text/html; charset=utf-8')
      res.end(`<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>常驻坐标隔离夹具</title>${styles}</head><body><output id="result" role="status" style="position:fixed;right:4px;bottom:36px;z-index:9999;background:white;color:black;font-size:11px">准备中</output><div id="root"></div><script>addEventListener('error',e=>document.getElementById('result').textContent='错误：'+e.message);addEventListener('unhandledrejection',e=>document.getElementById('result').textContent='错误：'+e.reason);</script><script type="module" src="/fixture.js"></script></body></html>`)
      return
    }
    if (assets.has(path.slice(1))) {
      res.setHeader('Content-Type', path.endsWith('.css') ? 'text/css' : 'text/javascript')
      res.end(assets.get(path.slice(1))); return
    }
    res.statusCode = 404; res.end('夹具没有真实接口')
  })
  server.listen(0, '127.0.0.1', () => console.log(`MANUAL_POSE_FIXTURE_URL=http://127.0.0.1:${server.address().port}/`))
  const close = () => { server.closeAllConnections(); server.close(() => process.exit(0)) }
  process.once('SIGINT', close); process.once('SIGTERM', close)
}
