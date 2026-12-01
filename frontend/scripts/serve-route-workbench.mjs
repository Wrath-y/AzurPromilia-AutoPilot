// 双工作台GUI验收专用服务：只种合成临时目录，永远使用MockRuntime。
import { spawn } from 'node:child_process'
import { mkdtemp, readFile, writeFile } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'
import path from 'node:path'
import net from 'node:net'

const root = fileURLToPath(new URL('../../', import.meta.url))
const output = await mkdtemp(path.join(root, 'out', 'route-workbench-gui-'))
const reserve = () => new Promise(resolve => {
  const server = net.createServer(); server.listen(0, '127.0.0.1', () => { const port = server.address().port; server.close(() => resolve(port)) })
})
const backendPort = await reserve(), frontendPort = await reserve()
const readonly = process.argv.includes('--readonly')
const python = path.join(root, '.venv', 'Scripts', 'python.exe')
const source = `import sys,json,tempfile,math
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from tools.frontend_ui_fixture import seed_ui_fixture,create_ui_app
from src.map.patrol_routes import validate_route
import uvicorn
root=Path(tempfile.mkdtemp(prefix='apap-route-workbench-'))
seed_ui_fixture(root)
from skibo.ui_preferences import mark_route_started
mark_route_started(root,'island','r-12345678','fixture-recent-run')
storefile=root/'special_kibo_outputs/patrol_routes.json'
store=json.loads(storefile.read_text(encoding='utf8'))
points=[dict(id='w'+str(i),x=-95+i*12,y=-20+math.sin(i/3)*12,track_t=i*.25,name='',must_reach=False,ground_arrival=False,altitude_seconds=0) for i in range(17)]
track=dict(version=1,reference_speed=900,ground_reference_speed=None,duration=4,samples=[dict(t=p['track_t'],x=p['x'],y=p['y'],phase='air',segment=1,heading=0) for p in points],intervals=[dict(id='w',key='W',start=.25,end=4,segment=1,phase='air'),dict(id='up',key='Space',start=.5,end=1.25,segment=1,phase='air'),dict(id='down',key='Ctrl',start=1.75,end=2.25,segment=1,phase='air')],turns=[],turn_source='raw_relative',issues=[])
recording=validate_route(dict(id='r-12345678',name='合成手动录制',follow_mode='recorded_path',input_track=track,waypoints=points)).to_dict()
store['maps']['island']['routes'][recording['id']]=recording
storefile.write_text(json.dumps(store,ensure_ascii=False),encoding='utf8')
static=Path(sys.argv[1])/'frontend/dist'
app,runtime=create_ui_app(root,token='workbench-fixture',readonly=sys.argv[3]=='true',static_dir=static)
Path(sys.argv[4]).write_text(json.dumps({'root':str(root),'backend_port':int(sys.argv[2]),'readonly':sys.argv[3]=='true'},ensure_ascii=False),encoding='utf8')
uvicorn.run(app,host='127.0.0.1',port=int(sys.argv[2]),log_level='error')
`
const script = path.join(output, 'mock-server.py')
await writeFile(script, source)
const backendLog = await import('node:fs').then(fs => fs.openSync(path.join(output, 'backend.log'), 'a'))
const frontLog = await import('node:fs').then(fs => fs.openSync(path.join(output, 'frontend.log'), 'a'))
const backend = spawn(python, ['-I', '-B', script, root, String(backendPort), String(readonly), path.join(output, 'fixture.json')], { cwd: root, stdio: ['ignore', backendLog, backendLog], windowsHide: true })
const frontend = spawn(process.execPath, [path.join(root, 'frontend/node_modules/vite/bin/vite.js'), '--host', '127.0.0.1', '--port', String(frontendPort), '--strictPort'], { cwd: path.join(root, 'frontend'), env: { ...process.env, KIBO_API: `http://127.0.0.1:${backendPort}` }, stdio: ['ignore', frontLog, frontLog], windowsHide: true })
let done = false
const stop = () => { if (done) return; done = true; backend.kill(); frontend.kill() }
process.on('SIGINT', stop); process.on('SIGTERM', stop); process.on('exit', stop)
for (let i = 0; i < 100; i++) {
  try {
    if (backend.exitCode !== null || frontend.exitCode !== null) throw new Error('隔离服务已提前退出')
    const [a, b] = await Promise.all([fetch(`http://127.0.0.1:${backendPort}/api/health`), fetch(`http://127.0.0.1:${frontendPort}/`)])
    if (a.ok && b.ok) {
      const details = JSON.parse(await readFile(path.join(output, 'fixture.json'), 'utf8'))
      const facts = { ...details, url: `http://127.0.0.1:${frontendPort}/?t=workbench-fixture`, output }
      await writeFile(path.join(output, 'service.json'), JSON.stringify(facts, null, 2))
      console.log(JSON.stringify(facts)); break
    }
  } catch (error) { if (i === 99) { stop(); throw error } }
  await new Promise(resolve => setTimeout(resolve, 100))
}
await new Promise(resolve => { backend.on('exit', resolve); frontend.on('exit', resolve) })
stop()
