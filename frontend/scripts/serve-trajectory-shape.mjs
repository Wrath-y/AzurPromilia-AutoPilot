// 自有回环端口的React/Leaflet线验收；数据为-I离线读取唯一run的投影副本。
import { createServer } from 'vite'
import { fileURLToPath } from 'node:url'
import { resolve } from 'node:path'
import { readFile, writeFile, mkdtemp } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
const root = fileURLToPath(new URL('../', import.meta.url))
if (!process.argv[2] || !process.argv[3]) throw Error('需要唯一run离线投影JSON及v25线投影JSON')
const source = JSON.parse(await readFile(process.argv[2], 'utf8'))
if (source.run_id !== '6e5102c01d344f9781b4852ed841011a') throw Error('只允许指定run')
source.v25 = JSON.parse(await readFile(process.argv[3], 'utf8')).shapes
const payload = JSON.stringify(source)
const cacheDir = await mkdtemp(resolve(tmpdir(), 'apap-shape-vite-'))
const evidenceDir = await mkdtemp(resolve(tmpdir(), 'apap-shape-render-'))
const server = await createServer({ root, cacheDir, configFile: false,
  resolve: { alias: { '@': resolve(root, 'src') } },
  plugins: [{ name: 'trajectory-shape-fixture', configureServer(server) {
    server.middlewares.use((req, res, next) => {
      if (req.url === '/trajectory-shape-image' && req.method === 'POST') {
        const chunks = []; let size = 0
        req.on('data', chunk => { size += chunk.length; if (size > 8_000_000) req.destroy(); else chunks.push(chunk) })
        req.on('end', () => { const png = Buffer.concat(chunks)
          if (!png.subarray(0, 8).equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]))) { res.statusCode = 400; res.end(); return }
          const file = resolve(evidenceDir, 'react-leaflet-line-comparison.png')
          void writeFile(file, png).then(() => { res.setHeader('Content-Type', 'application/json'); res.end(JSON.stringify({ path: file })) })
        })
      } else if (req.url === '/trajectory-shape-source') {
        res.setHeader('Content-Type', 'application/json; charset=utf-8'); res.setHeader('Cache-Control', 'no-store'); res.end(payload)
      } else if (req.url === '/') {
        void server.transformIndexHtml('/', '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>真实轨迹线 React/Leaflet 验收</title><style>body{margin:0;background:#f4f6f8}#result{display:block;font:14px Microsoft YaHei,sans-serif;min-height:60px;padding:12px}#root{height:640px;width:1100px}</style></head><body><output id="result">正在验证真实轨迹线</output><div id="root"></div><script type="module" src="/scripts/trajectory-shape-fixture.jsx"></script></body></html>').then(html => {
          res.setHeader('Content-Type', 'text/html; charset=utf-8'); res.end(html)
        })
      } else if (req.url.startsWith('/api/')) { res.statusCode = 404; res.end('没有控制后端') }
      else next()
    })
  } }, react(), tailwindcss()], server: { host: '127.0.0.1', port: 0, strictPort: true, hmr: false, open: false } })
await server.listen()
server.printUrls()
