// 纯数据专项；真实Canvas与REST/React动态链另由live-trajectory-fixture验证。
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { pathToFileURL } from 'node:url'
import ts from 'typescript'
const load=async path=>`data:text/javascript;base64,${Buffer.from(ts.transpileModule(await readFile(new URL(path,import.meta.url),'utf8'),{
  compilerOptions:{module:ts.ModuleKind.ESNext,target:ts.ScriptTarget.ES2022}}).outputText).toString('base64')}`
const clock=await load('../src/lib/refresh-cycle.ts')
const data=ts.transpileModule(await readFile(new URL('../src/features/map/data.ts',import.meta.url),'utf8'),{
  compilerOptions:{module:ts.ModuleKind.ESNext,target:ts.ScriptTarget.ES2022}}).outputText.replace(/['"]@\/lib\/refresh-cycle['"]/g,JSON.stringify(clock))
const {trajectoryShape}=await import(`data:text/javascript;base64,${Buffer.from(data).toString('base64')}`)
const {mergeObservations}=await import(await load('../src/lib/observations.ts'))
// 普通AA原显示合同保留；原生固定时箱/短尾由check-trajectory-shape专项验证。
const p=(i,x,y,extras={})=>({x,y,kind:'estimated',source:'fused_estimate',run_id:'r',map_id:'m',route_id:'route',segment_id:1,
  seq:i+1,frame_seq:i+1,capture_timestamp:1+i*.04,uncertainty_world:4,...extras})
const zig=Array.from({length:50},(_,i)=>p(i,i*.8,i===0||i===49?0:i%2?2:-2))
const before=JSON.stringify(zig), shaped=trajectoryShape(zig).flat()
assert.equal(JSON.stringify(zig),before,'显示去齿改了source')
assert.deepEqual(shaped[0],zig[0]);assert.deepEqual(shaped.at(-1),zig.at(-1))
const rough=rows=>rows.slice(1,-1).reduce((n,q,i)=>n+Math.abs(rows[i].y-2*q.y+rows[i+2].y),0)
assert.ok(rough(shaped)<rough(zig)*.7,'高频去齿无收益')
for(let i=0;i<zig.length;i++)assert.ok(Math.hypot(shaped[i].x-zig[i].x,shaped[i].y-zig[i].y)<=2.400001,'超过显示位移上限')
const corner=[[0,0],[5,0],[10,0],[15,0],[15,5],[15,10],[15,15]].map(([x,y],i)=>p(i,x,y,{capture_timestamp:1+i*.1,uncertainty_world:1}))
assert.deepEqual(trajectoryShape(corner).flat()[3],corner[3],'真实直角被切掉')
const turn=[[0,0],[5,0],[10,0],[15,0],[10,0],[5,0],[0,0]].map(([x,y],i)=>p(i,x,y,{capture_timestamp:1+i*.1,uncertainty_world:1}))
assert.deepEqual(trajectoryShape(turn).flat()[3],turn[3],'折返点消失')
const hover=[p(0,0,0),p(1,5,0),p(2,5,0),p(3,5,0),p(4,10,0)]
assert.deepEqual(trajectoryShape(hover).flat(),hover,'悬停点被移位')
assert.deepEqual(trajectoryShape([p(0,0,0),p(1,1,0),p(2,30,0,{break_before:true}),p(3,31,0)]).map(p=>p.length),[2,2])
assert.deepEqual(trajectoryShape([p(0,0,0,{phase:'air'}),p(1,1,0,{phase:'ground'}),p(2,2,0,{phase:'ground'})]).map(p=>p.length),[1,2])
const delta=(points,extras={})=>({contract:'patrol-observation-v1',projection_version:'trajectory-shape-v1',stream_id:'s',run_id:'r',map_id:'m',
  state:'running',points,reset:false,first_seq:1,last_seq:points.at(-1)?.seq??0,next_seq:points.at(-1)?.seq??0,more:false,truncated:false,
  truncated_before_seq:0,discontinuity:null,poll_after_ms:750,sweep:{radius_units:147,mode:'observation',actual_coverage_eligible:false,daily_visits_eligible:false,note:'示意'},...extras})
let view=mergeObservations(undefined,delta([p(0,0,0)],{reset:true}))
view=mergeObservations(view,delta([p(1,1,0)]));assert.equal(view.points.length,2)
assert.equal(mergeObservations(view,delta([p(1,1,0)])).points.length,2,'重连重复点')
const final=mergeObservations(view,delta([p(0,0,0),p(1,1,0)],{stream_id:'replacement',reset:true,state:'finalized'}))
assert.equal(final.points.length,2,'替换列表reset重复追加')
const native=(i,x,y)=>p(i,x,y,{kind:'input_track_fix',source:'input_track_sift'})
const mix=mergeObservations(view,delta([native(2,2,0)]));assert.equal(mix.sweep.mode,'mixed')
const reverse=mergeObservations(undefined,delta([native(0,0,0),p(1,1,0)],{reset:true}));assert.equal(reverse.sweep.mode,'mixed')
view=mergeObservations(view,delta([p(4,4,0)],{first_seq:5,next_seq:5,last_seq:5,truncated:true,truncated_before_seq:4,reset:true}))
assert.equal(view.points.length,1);assert.equal(view.points[0].break_before,true)
assert.throws(()=>mergeObservations(view,delta([p(5,5,0,{map_id:'other'})])),/身份/)
if(process.argv[2]) {
  const base=pathToFileURL(process.argv[2].replace(/\\/g,'/').replace(/\/?$/,'/'))
  const metrics=paths=>({length:paths.reduce((n,path)=>n+path.slice(1).reduce((s,p,i)=>s+Math.hypot(p.x-path[i].x,p.y-path[i].y),0),0),
    second_difference:paths.reduce((n,path)=>n+path.slice(1,-1).reduce((s,p,i)=>s+Math.hypot(path[i].x-2*p.x+path[i+2].x,path[i].y-2*p.y+path[i+2].y),0),0)})
  for(const rid of ['f5e3699c23624d4cb48c62b3f5fb89df','d821eec293d2439d899383939a807508']) {
    const report=JSON.parse(await readFile(new URL(rid+'/summary.json',base),'utf8'))
    const raw=report.trajectory.map((p,i)=>({...p,seq:i+1,break_before:i===0||p.kind!==report.trajectory[i-1].kind||p.capture_timestamp-report.trajectory[i-1].capture_timestamp>=(p.kind==='input_track_fix'?.45:2)}))
    const before=JSON.stringify(raw), after=trajectoryShape(raw), rawPaths=[]
    for(const p of raw) { if(!rawPaths.length||p.break_before)rawPaths.push([]);rawPaths.at(-1).push(p) }
    const a=metrics(rawPaths),b=metrics(after),moved=after.flat().filter((p,i)=>p.x!==raw[i].x||p.y!==raw[i].y).length
    const reduced=(a.second_difference-b.second_difference)/a.second_difference
    assert.equal(JSON.stringify(raw),before);assert.ok(moved>0,'真实run未去齿 '+rid)
    assert.ok(b.length<=a.length&&reduced>0,'真实run去齿负收益 '+rid)
    console.log(JSON.stringify({run:rid,points:raw.length,moved,raw:a,display:b,high_frequency_reduction:reduced}))
  }
}
console.log('v24显示契约通过：保序增量/重连/替换/截断/双控制器混合、只读去齿及拐角/折返/悬停/phase/gap保护')
