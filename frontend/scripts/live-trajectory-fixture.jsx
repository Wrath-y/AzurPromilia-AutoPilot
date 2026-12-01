// v24生产REST+真实React/Leaflet专项；仅静态目录替身，观察流/归档/WS均走后端。
import { createRoot } from 'react-dom/client'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import L from 'leaflet'
import { MapView } from '@/features/map/MapView'
import { useEngineStream } from '@/lib/useEngineStream'
import { useEngine } from '@/stores/engine'
import { useUi } from '@/stores/ui'
import { trajectoryShape } from '@/features/map/data'
import 'leaflet/dist/leaflet.css'
import '@/index.css'

const mid='sprout_valley', other='felis', inputRun='f5e3699c23624d4cb48c62b3f5fb89df', normalRun='d821eec293d2439d899383939a807508'
const rawFetch=window.fetch.bind(window), qc=new QueryClient({defaultOptions:{queries:{retry:false}}})
const result=document.getElementById('result'), checks=[], evidence=[]
window.__trajectoryEvidence=evidence
const geometry=id=>({id,name:id===mid?'新芽山谷':'弗利斯城邦',revision:'v24-fixture',world_size:[4096,4096],spawns:[],teleports:[],bosses:[],holes:[],boundary:[]})
const store={routes:[],active_route_id:null}
const request=async(path,options)=>{const r=await rawFetch(path,{...options,headers:{'X-Kibo-Token':'trajectory-test',...options?.headers}});if(!r.ok)throw Error(`${path}: ${r.status}`);return r.json()}
window.fetch=async(url,options)=>{
  const path=new URL(url,location.href).pathname
  if (!path.startsWith('/api/')) return rawFetch(url,options)
  if(options?.method&&options.method!=='GET')throw Error('生产写入禁止')
  if(path.endsWith('/observations')||path.endsWith('/viewer'))return rawFetch(url,options)
  const map=path.split('/')[3]
  const values={ '/api/maps':{maps:[geometry(mid),geometry(other)]},
    '/api/config/schema':{ready:true,categories:[{items:[{key:'地图',value:mid}]}]},
    '/api/layers':{layers:[{key:'estimated',default:true,color:'#7615ac'},{key:'trajectoryRaw',default:false,color:'#c084fc'},
      {key:'estCoverage',default:true,color:'#ff5964'},{key:'coverage',default:false,color:'#2ee6ff'},{key:'planned',default:false,color:'#63b6ff'}],rainbow:[]},
    [`/api/maps/${map}/geometry`]:{map:geometry(map)},[`/api/maps/${map}/tiles`]:{available:false,state:'unavailable'},
    [`/api/maps/${map}/routes`]:{route_store:store},[`/api/maps/${map}/sightings`]:{data:{groups:[]}},[`/api/maps/${map}/eggs`]:{data:{groups:[]}}}
  if(!(path in values))throw Error('未声明读取 '+path)
  return Response.json(values[path])
}
const NativeSocket=window.WebSocket
let lastSocket
window.WebSocket=class extends NativeSocket {constructor(...args){super(...args);lastSocket=this}}
useUi.setState({page:'patrol',mapId:mid,runId:null,followPlayer:false,layers:{estimated:true,trajectoryRaw:false,estCoverage:true,coverage:false,planned:false}})
function Fixture(){useEngineStream();return <div style={{height:'78vh'}}><MapView/></div>}
createRoot(document.getElementById('root')).render(<QueryClientProvider client={qc}><Fixture/></QueryClientProvider>)
const wait=async(fn,why)=>{const end=performance.now()+8000;while(!fn()){if(performance.now()>end)throw Error(why);await new Promise(r=>setTimeout(r,16))}}
const check=(yes,why)=>{if(!yes)throw Error(why)}
const record=(name,details={})=>{checks.push(name);evidence.push({name,...details});result.textContent=`验证中 ${checks.length}：${name}`}
const delta=()=>qc.getQueryData(['observations',mid])
const layers=()=>Object.values(window.__kiboMap?._layers??{})
const lines=()=>layers().filter(layer=>layer instanceof L.Polyline&&layer.options.color==='#7615ac')
const dots=()=>layers().filter(layer=>layer instanceof L.CircleMarker&&layer.options.fillColor==='#c084fc')
const cover=()=>layers().find(layer=>layer.canvas?.classList?.contains('map-coverage-canvas'))
const image=()=>{const c=cover()?.canvas;return c?c.getContext('2d').getImageData(0,0,c.width,c.height).data:null}
const pixels=()=>{const d=image();if(!d)return 0;let n=0;for(let i=3;i<d.length;i+=4)if(d[i])n++;return n}
const step=async action=>{await request('/fixture/'+action,{method:'POST'});await qc.invalidateQueries({queryKey:['observations']})}
const coords=()=>lines().map(line=>line.getLatLngs().map(p=>[p.lng,p.lat]))
const assertSharedShape=()=>{
  const paths=cover()?.trajectorySpecs.flatMap(spec=>spec.paths.filter(path=>path.length>1).map(path=>path.map(p=>[p.x,p.y])))??[]
  check(JSON.stringify(coords())===JSON.stringify(paths),'线与覆盖使用了不同断段/形状')
}
async function run(){
  await wait(()=>window.__kiboMap&&delta(),'地图与生产内存API未就绪')
  window.__kiboMap.setView([20,30],3,{animate:false})
  for(const mode of ['input','normal']){
    await step(mode)
    await wait(()=>delta()?.points.length===0&&cover()?.trajectorySpecs.length===0&&pixels()===0,'重置没有清空画布')
    await step('one');await wait(()=>delta()?.points.length===1&&cover()?.trajectorySpecs.flatMap(s=>s.paths.flat()).length===1&&pixels()>0,'第一帧未即时绘制coverage')
    await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))
    const first=pixels();check(lines().length===0,'单点伪造连线')
    await step('two');await wait(()=>delta()?.points.length===2&&lines().length===1&&pixels()>first,'第二帧线/coverage未更新')
    check(delta().points[1].seq===2&&delta().points[1].x===60,'增量丢失顺序/坐标')
    check(delta().points[0].source===(mode==='input'?'input_track_sift':'fused_estimate'),'控制器来源混合')
    check(dots().length===0,'默认仍展示全量原始散点');assertSharedShape()
    record(mode+'运行中两帧更新',{points:2,coverage_pixels_before:first,coverage_pixels_after:pixels(),source:delta().points[0].source})
    await step('expire');await wait(()=>delta()?.state==='stale','过期状态未发布')
    check(delta().points.length===2&&lines().length===1,'过期删除已提交历史或造新点')
    record(mode+'过期保留已提交轨迹')
    await step('pause');await wait(()=>delta()?.state==='paused','暂停未发布')
    await step('resume');await step('two');await wait(()=>delta()?.points.length===3,'恢复新点未提交')
    check(delta().points[2].break_before&&delta().points[2].break_reasons.includes('pause'),'暂停恢复跨缺口连线')
    assertSharedShape();record(mode+'暂停恢复显式断段')
    await step('stop');await wait(()=>delta()?.state==='stopped','停止未发布')
    check(delta().points.length===3,'停止丢失尾点');record(mode+'停止尾点保留')
  }
  const old=delta().stream_id
  await useUi.getState().setMapId(other)
  await wait(()=>window.__kiboMap&&qc.getQueryData(['observations',other])?.state==='unavailable','切图仍沿用旧观察流')
  check(lines().length===0&&pixels()===0,'其他地图残留旧轨迹或覆盖')
  await useUi.getState().setMapId(mid)
  await wait(()=>delta()?.stream_id===old&&lines().length===1,'切回地图未补回当前有界观察窗')
  record('切图隔离与切回重读')
  await wait(()=>useEngine.getState().connected,'WS未连接')
  const socket=lastSocket;socket.close(1000)
  await wait(()=>!useEngine.getState().connected,'真实WS未断开')
  await wait(()=>useEngine.getState().connected&&lastSocket!==socket,'WS未自动重连')
  check(delta().points.length===3,'重连重复拼接最新pose');record('WS断开重连不重建或重复轨迹')
  for(const [action,rid,count,kind] of [['actual-input',inputRun,1322,'input_track_fix'],['actual-normal',normalRun,88,'estimated']]){
    await step(action)
    await wait(()=>delta()?.run_id===rid&&delta()?.points.length===count,'真实run增量分页不完整 '+rid)
    const raw=delta().points, expected=trajectoryShape(raw).filter(p=>p.length>1&&p[0].kind!=='verified').map(path=>path.map(p=>[p.x,p.y]))
    window.__kiboMap.fitBounds(L.latLngBounds(raw.map(p=>[p.y,p.x])),{padding:[20,20],animate:false})
    await wait(()=>JSON.stringify(coords())===JSON.stringify(expected)&&pixels()>0,'真实run没有实际线/coverage')
    assertSharedShape()
    const liveCoords=coords(), liveCover=cover().trajectorySpecs.map(s=>({id:s.id,paths:s.paths.map(p=>p.map(v=>[v.x,v.y]))}))
    const archive=(await request(`/api/maps/${mid}/viewer?run=${rid}`)).state
    check(JSON.stringify(raw.map(p=>[p.x,p.y,p.kind]))===JSON.stringify(archive.trajectory.map(p=>[p.x,p.y,p.kind])),'原始坐标被改写')
    const moved=raw.filter((p,i)=>{const q=trajectoryShape(raw).flat()[i];return q&&(p.x!==q.x||p.y!==q.y)}).length
    if(kind==='input_track_fix')check(moved>0,'默认去齿没有产生显示变化')
    useUi.setState({layers:{...useUi.getState().layers,trajectoryRaw:true}})
    await wait(()=>dots().length===count,'原始散点显式对照不完整')
    check(JSON.stringify(dots().map(l=>{const p=l.getLatLng();return[p.lng,p.lat]}))===JSON.stringify(raw.map(p=>[p.x,p.y])),'原始散点对照变形')
    useUi.setState({page:'history',runId:rid})
    await wait(()=>JSON.stringify(coords())===JSON.stringify(liveCoords),'结束归档形状与运行时不一致')
    await wait(()=>JSON.stringify(cover().trajectorySpecs.map(s=>({id:s.id,paths:s.paths.map(p=>p.map(v=>[v.x,v.y]))})))===JSON.stringify(liveCover),'归档覆盖形状不同')
    check(archive.trajectory_sweep.actual_coverage_eligible===false,'归档扩大实际覆盖资格')
    record('真实run读回/显示/coverage/归档一致',{run:rid,points:count,moved_display_points:moved,line_segments:lines().length,raw_dots:dots().length,sweep:archive.trajectory_sweep.mode})
    useUi.setState({page:'patrol',runId:null,layers:{...useUi.getState().layers,trajectoryRaw:false}})
  }
  result.textContent='通过：'+checks.join('；')
  window.__trajectoryPassed=true
}
run().catch(error=>{result.textContent='失败：'+error.message+'；已通过：'+checks.join('；');window.__trajectoryError=error.stack;console.error(error)})
