import assert from 'node:assert/strict'
import {readFile,writeFile} from 'node:fs/promises'
import ts from 'typescript'
const load = async path => {
  const src=await readFile(new URL(path,import.meta.url),'utf8')
  const js=ts.transpileModule(src,{compilerOptions:{target:ts.ScriptTarget.ES2022,module:ts.ModuleKind.ESNext}}).outputText
  return import('data:text/javascript;base64,'+Buffer.from(js).toString('base64'))
}
const {shapePreview,heightProfile,actionLeg,deriveRecordedEdit,deleteRecordedPoints,moveRecordedPoint,netVerticalSeconds,recordedVerticalLocks,routeDocumentVersion,sameRecordedVertical}=await load('../src/lib/recorded-edit.ts')
const pts=Array.from({length:15},(_,i)=>({id:'p'+i,x:i*8,y:i%2*.25,name:'',track_t:i,must_reach:false,ground_arrival:false,altitude_seconds:0}))
const event=(id,key,start,end)=>({id,key,start,end,phase:'air',segment:1})
const track={version:1,duration:14,reference_speed:907,samples:pts.map(({x,y,track_t:t})=>({x,y,t,phase:'air',heading:0,segment:1})),intervals:[event('w','W',0,14),event('up','Space',2,3.137),event('down','Ctrl',8.512,9.649)],turns:[],turn_source:'raw_relative',issues:[]}
const route={id:'custom-trace',follow_mode:'recorded_path',waypoints:pts,input_track:track}
const simplify=(r,n=4)=>shapePreview(r,0,r.waypoints.length-1,n,2)
const flat=simplify(route);assert.equal(flat.points.length,4);assert.equal(flat.removed,11)
assert.deepEqual(flat.points.map(p=>p.id),[...new Set(flat.points.map(p=>p.id))])
assert.deepEqual(heightProfile(track).map(({t,h})=>[t,+h.toFixed(6)]),[[0,0],[2,0],[3.137,1.137],[8.512,1.137],[9.649,0],[14,0]])
assert.equal(shapePreview(route,1,3,2,2).removed,1);assert.notEqual(actionLeg(flat.points,2),'无对应段');assert.strictEqual(track.intervals[1].end,3.137)
for(const modify of [r=>{r.waypoints[2].must_reach=true},r=>{r.waypoints[2].recording_gap_before=true},r=>{r.waypoints[2].x=50},r=>{r.input_track.intervals[0].start=4}]) {
 const r=structuredClone(route);modify(r);assert.ok(simplify(r,2).points.some(p=>p.id==='p2'))
}
const legacy=structuredClone(route);delete legacy.input_track;legacy.waypoints[2].altitude_seconds=1.137;assert.ok(simplify(legacy).points.some(p=>p.id==='p2'))
const sub=shapePreview(route,2,8,2,2);assert.deepEqual(sub.points.slice(0,3),pts.slice(0,3));assert.deepEqual(sub.points.slice(-7),pts.slice(-7))
if(process.argv.length===4){
 const r=JSON.parse(await readFile(process.argv[2],'utf8')),before=structuredClone(r.input_track)
 const p=shapePreview(r,0,r.waypoints.length-1,4,3);assert.ok(p.removed>0)
 r.waypoints=p.points;assert.deepEqual(r.input_track,before)
 await writeFile(process.argv[3],JSON.stringify(r),{flag:'wx'});console.log(`真实新草稿：精简 ${p.removed} 点，保留 ${r.waypoints.length} 点和完整时间线`)
}
const source=JSON.stringify(route.input_track)
const removed=deleteRecordedPoints(route,['p2','p3','p4'],'server-source')
assert.deepEqual(removed.recorded_edit.spans.map(s=>[s.start_id,s.end_id,s.start_t,s.end_t]),[['p1','p5',1,5]])
assert.equal(removed.recorded_edit.spans[0].net_vertical_seconds,1.137)
assert.equal(JSON.stringify(removed.input_track),source)
const merged=deleteRecordedPoints(removed,['p5','p6'],'server-source')
assert.deepEqual(merged.recorded_edit.spans.map(s=>[s.start_id,s.end_id]),[['p1','p7']])
assert.equal(merged.recorded_edit.spans[0].net_vertical_seconds,1.137)
const dragged=moveRecordedPoint(route,'p4',{x:33,y:4},'server-source')
assert.deepEqual(dragged.recorded_edit.spans.map(s=>[s.start_id,s.end_id]),[['p3','p4'],['p4','p5']])
assert.equal(JSON.stringify(dragged.input_track),source)
const disjoint=deleteRecordedPoints(route,['p2','p8'],'server-source')
assert.deepEqual(disjoint.recorded_edit.spans.map(s=>[s.start_id,s.end_id]),[['p1','p3'],['p7','p9']])
assert.equal(netVerticalSeconds(track,2.5,9),.149)
assert.throws(()=>deleteRecordedPoints(route,['p0'],'server-source'),/首尾/)
assert.throws(()=>deleteRecordedPoints(route,['p14'],'server-source'),/首尾/)
const gap=structuredClone(route);gap.waypoints[4].recording_gap_before=true
assert.throws(()=>deriveRecordedEdit(gap,gap.waypoints.filter(p=>p.id!=='p4'),'server-source'),/缺口/)
assert.equal(deriveRecordedEdit(route,flat.points).source_digest,'')
const overlay = { version: 1, source_digest: 'server-source', overrides: [{ source_id: 'down', start: 8, seconds: .75 }] }
const editedVertical = { ...route, recorded_vertical: overlay }
const locks = recordedVerticalLocks({ ...track, intervals: [
  event('w', 'W', 0, 14), { ...event('launch', 'Space', 1, 2), phase: 'takeoff' },
  event('continuation', 'Space', 2, 2.5), event('up', 'Space', 3, 3.5),
  { ...event('landing', 'Ctrl', 4, 4.5), phase: 'landing' }, event('down', 'Ctrl', 8.512, 9.649),
] })
assert.deepEqual([...locks.keys()], ['launch', 'continuation', 'landing'])
assert.match(recordedVerticalLocks(track).get('up'), /首个 Space/)
assert.match(recordedVerticalLocks({ ...track, issues: ['位置缺口'] }).get('down'), /证据缺口/)
assert.equal(routeDocumentVersion(route), 1)
assert.equal(routeDocumentVersion(removed), 2)
assert.equal(routeDocumentVersion(editedVertical), 3)
assert.equal(routeDocumentVersion({ ...removed, recorded_vertical: overlay }), 3)
assert.equal(sameRecordedVertical(overlay, JSON.parse(JSON.stringify(overlay))), true)
assert.equal(sameRecordedVertical(overlay), false)
assert.equal(sameRecordedVertical(overlay, { ...overlay, overrides: [{ ...overlay.overrides[0], seconds: 1 }] }), false)
assert.deepEqual(deleteRecordedPoints(editedVertical, ['p2'], 'server-source').recorded_vertical, overlay)
assert.equal(JSON.stringify(editedVertical.input_track), source)
console.log('录制区间 15→4、升降精度、空间保护、几何派生、净 Space−Ctrl、升降锁定、版本 3 导出与不可变源通过')
