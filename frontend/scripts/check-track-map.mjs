// 为真实组件测试启动专用只回环服务，不复用开发服务器、浏览器或任何后端。
import { createServer } from 'vite'
import { fileURLToPath } from 'node:url'
import { resolve } from 'node:path'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
const root = fileURLToPath(new URL('../', import.meta.url))
const livePort = Number(process.argv[2] ?? 0)
const trajectory = process.argv[3] === 'trajectory'
if (process.argv[2] && (!Number.isInteger(livePort) || livePort < 1024 || livePort > 65535 || livePort === 17799)) throw Error('无效的隔离夹具端口')
const proxy = livePort ? { '/fixture/': `http://127.0.0.1:${livePort}`,
  ...(trajectory ? { '/api/': { target: `http://127.0.0.1:${livePort}`, ws: true } }
    : { '/api/ws': {target:`http://127.0.0.1:${livePort}`,ws:true} }) } : undefined
const entry = trajectory ? 'live-trajectory-fixture' : livePort ? 'input-track-display-fixture' : 'track-map-fixture'
const server = await createServer({ root, cacheDir: 'node_modules/.cache/track-map-vite', configFile: false, resolve: { alias: { '@': resolve(root, 'src') } },
  plugins: [{ name: 'isolated-fixture', configureServer(server) {
    server.middlewares.use((req, res, next) => {
      if (req.url === '/' || livePort && req.url === `/?t=${trajectory ? 'trajectory-test' : 'display-test'}`) {
        void server.transformIndexHtml('/', `<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>录制地图离线回归</title></head><body><output id="result">正在验证</output><div id="root"></div><script type="module" src="/scripts/${entry}.jsx"></script></body></html>`).then(html => {res.setHeader('Content-Type','text/html; charset=utf-8');res.end(html)})
      } else if (req.url.startsWith('/api/') && !trajectory) { res.statusCode = 404; res.end('此测试没有后端') }
      else next()
    })
  } }, react(), tailwindcss()], server: {host:'127.0.0.1',port:trajectory ? 41876 : livePort ? 41874 : 41873,strictPort:true,hmr:false,open:false,proxy} })
await server.listen()
server.printUrls()
