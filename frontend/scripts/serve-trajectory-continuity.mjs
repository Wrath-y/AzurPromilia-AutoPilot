// 自有回环端口，真实run离线数据＋生产React/Leaflet；没有游戏/控制后端。
import { createServer } from 'vite'
import { fileURLToPath } from 'node:url'
import { resolve } from 'node:path'
import { readFile, writeFile, mkdtemp, mkdir } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
const root = fileURLToPath(new URL('../', import.meta.url))
if (!process.argv[2] || !process.argv[3]) throw Error('需要唯一run离线投影和新证据目录')
const source = JSON.parse(await readFile(process.argv[2], 'utf8'))
if (source.run_id !== 'b79f4e1ecd7a43fda1a032cddfc7da86' || source.raw.length !== 1730) throw Error('只允许指定1730点run')
const payload = JSON.stringify(source), evidenceDir = resolve(process.argv[3])
await mkdir(evidenceDir, { recursive: true })
const cacheDir = await mkdtemp(resolve(tmpdir(), 'apap-continuity-vite-'))
const server = await createServer({ root, cacheDir, configFile: false,
  resolve: { alias: { '@': resolve(root, 'src') } },
  plugins: [{ name: 'trajectory-continuity-fixture', configureServer(server) {
    server.middlewares.use((req, res, next) => {
      const url = req.url?.split('?')[0]
      if (url === '/continuity-evidence' && req.method === 'POST') {
        const chunks = []; let size = 0
        req.on('data', chunk => { size += chunk.length; if (size > 4_000_000) req.destroy(); else chunks.push(chunk) })
        req.on('end', () => {
          try {
            const data = JSON.parse(Buffer.concat(chunks).toString('utf8'))
            if (data.run !== source.run_id || data.source_sha256 !== source.summary_sha256) throw Error('证据身份不符')
            void writeFile(resolve(evidenceDir, 'browser-evidence.json'), JSON.stringify(data, null, 2)).then(() => {
              res.setHeader('Content-Type', 'application/json'); res.end(JSON.stringify({ ok: true }))
            })
          } catch { res.statusCode = 400; res.end() }
        })
      } else if (url === '/continuity-source') {
        res.setHeader('Content-Type', 'application/json; charset=utf-8'); res.setHeader('Cache-Control', 'no-store'); res.end(payload)
      } else if (url === '/') {
        void server.transformIndexHtml('/', '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>v29 真实航迹显示验收</title><style>body{margin:0;background:#f8fafc;font:14px Microsoft YaHei,sans-serif;color:#142233}header{padding:12px 18px}h1{font-size:20px;margin:0 0 6px}button{margin:8px 8px 4px 0;border:1px solid #64748b;border-radius:7px;background:white;padding:6px 14px}#result{display:block;white-space:pre-wrap;min-height:44px}#root{height:640px;width:1100px;margin:0 18px 18px;border:1px solid #cbd5e1}</style></head><body><header><h1>指定1730点航迹 · v29显示验收</h1><p>生产React / Leaflet，真实记录只读回放；底图与REST目录为夹具，不连接游戏。</p><button id="run">运行全部验收</button><button id="marker">Marker回放20秒</button><output id="result" aria-live="polite">等待开始</output></header><div id="root"></div><script type="module" src="/scripts/trajectory-continuity-fixture.jsx"></script></body></html>').then(html => {
          res.setHeader('Content-Type', 'text/html; charset=utf-8'); res.end(html)
        })
      } else if (url?.startsWith('/api/')) { res.statusCode = 404; res.end('无控制后端') }
      else next()
    })
  } }, react(), tailwindcss()], server: { host: '127.0.0.1', port: 0, strictPort: true, hmr: false, open: false } })
await server.listen()
server.printUrls()
