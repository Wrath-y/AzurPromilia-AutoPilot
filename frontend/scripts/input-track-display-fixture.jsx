// 启动 tests/test_input_track_display.py 的隔离回环夹具后，将其端口传给 check-track-map.mjs。
// WS、帧发布和历史投影均来自该夹具；断言读实际 React/Leaflet 图元，不直接注入引擎状态。
import { createRoot } from 'react-dom/client'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import L from 'leaflet'
import { MapView } from '@/features/map/MapView'
import { useEngineStream } from '@/lib/useEngineStream'
import { useEngine } from '@/stores/engine'
import { useUi } from '@/stores/ui'
import 'leaflet/dist/leaflet.css'
import '@/index.css'

const mid='sprout_valley', rid='rec-05843aad51af-all', runId='585deb03ff6a4790a56619c7172b8b0b'
const geometry={id:mid,name:'新芽山谷',revision:'mock',world_size:[4096,4096],spawns:[],teleports:[],bosses:[],holes:[],boundary:[]}
const rawFetch=window.fetch.bind(window), qc=new QueryClient({defaultOptions:{queries:{retry:false}}})
const read = async (path,options) => {const r=await rawFetch(path,options);if(!r.ok)throw Error(`${path}: ${r.status}`);return r.json()}
const history=await read('/fixture/history')
const store={routes:[],active_route_id:null}
let trajectory=[]
const view=()=>({planned_routes:[],route_store:store,coverage:{radius_units:1},trajectory})
window.fetch=async (url,options)=>{
  const path=new URL(url,location.href).pathname
  if(!path.startsWith('/api/'))return rawFetch(url,options)
  if(options?.method && options.method!=='GET')throw Error('本夹具不接受产品写入')
  const expected={ '/api/maps':{maps:[geometry]},'/api/config/schema':{ready:true,categories:[{items:[{key:'地图',value:mid}]}]},
    '/api/layers':{layers:[{key:'estimated',default:true,color:'#7615ac'}],rainbow:[]},
    [`/api/maps/${mid}/geometry`]:{map:geometry},[`/api/maps/${mid}/tiles`]:{available:false,state:'unavailable'},
    [`/api/maps/${mid}/routes`]:{route_store:store},[`/api/maps/${mid}/viewer`]:{state:view()},
    [`/api/maps/${mid}/sightings`]:{data:{groups:[]}},[`/api/maps/${mid}/eggs`]:{data:{groups:[]}}}
  if(!expected[path])throw Error('未声明只读请求：'+path)
  return Response.json(expected[path])
}
// 只记录真实 WS 实例，用于验证主动断线与 hook 自动重连，不替代消息/广播。
const NativeSocket=window.WebSocket
let lastSocket
window.WebSocket=class extends NativeSocket { constructor(...args){super(...args);lastSocket=this} }
useUi.setState({page:'patrol',mapId:mid,runId:null,followPlayer:false,layers:{estimated:true}})
function MapStream(){useEngineStream();return <div style={{height:'70vh'}}><MapView/></div>}
createRoot(document.getElementById('root')).render(<QueryClientProvider client={qc}><MapStream/></QueryClientProvider>)
const result=document.getElementById('result'), passed=[]
const wait=async(fn,why)=>{const end=performance.now()+3500;while(!fn()){if(performance.now()>end)throw Error(why);await new Promise(r=>setTimeout(r,8))}}
const check=(yes,why)=>{if(!yes)throw Error(why)}
const elements=()=>Object.values(window.__kiboMap?._layers??{})
const player=()=>elements().find(l=>l instanceof L.Marker&&l.getElement()?.querySelector('.map-player'))
const state=()=>useEngine.getState().snapshot
const frame=async(step,x,y,tag)=>{
  const p=await read('/fixture/frame/'+step,{method:'POST'})
  await wait(()=>{const l=player();return state().input_track_pose?.captured_at===p.captured_at && l?.getLatLng().lng===x && l.getLatLng().lat===y && l.getElement().querySelector(`.map-player svg ${tag}`)},'WS 源帧未抵达正确的实际地图标记 '+step)
  check(state().input_track_pose.source==='input_track_sift'&&state().input_track_pose.route_id===rid,'来源不符')
  return p
}
async function run(){
  await wait(()=>window.__kiboMap && useEngine.getState().connected && 'input_track_pose' in state(),'地图或已鉴权 WS 未就绪')
  // 初始轮询为常规节拍；给它一次空槽轮询，然后逐帧改变采样位置。
  await new Promise(r=>setTimeout(r,520))
  const a=await frame(1,14,20,'path');passed.push('有方向帧 (14,20) 画箭头')
  const b=await frame(2,31,44,'circle');check(b.captured_at>a.captured_at&&!player().getElement().querySelector('svg path'),'第二帧仍沿用旧方向');passed.push('同连接第二帧 (31,44) 画点，不借先验')
  await wait(()=>!player()&&!state().input_track_pose,'过期点未撤下');passed.push('无新帧自动清除')
  await frame(3,31,44,'circle');const oldSocket=lastSocket;oldSocket.close(1000)
  await wait(()=>!useEngine.getState().connected&&!player()&&!state().input_track_pose,'断开 WS 后旧点仍可见');passed.push('实际 WS 断开即撤点')
  await read('/fixture/frame/0',{method:'POST'})
  const lastReceipt=useEngine.getState().receivedAt
  await wait(()=>useEngine.getState().connected&&lastSocket!==oldSocket&&useEngine.getState().receivedAt>lastReceipt&&'input_track_pose' in state()&&!state().input_track_pose&&!player(),'失焦时重连复活旧点');passed.push('后台失焦、WS 重连无回退点')
  trajectory=history; useUi.setState({page:'history',runId,layers:{estimated:true}})
  const dots=()=>elements().filter(l=>l instanceof L.CircleMarker&&l.options.color==='#7615ac')
  const lines=()=>elements().filter(l=>l instanceof L.Polyline&&l.options.color==='#7615ac')
  await wait(()=>dots().length===745,'实录点数错误：'+dots().length)
  const expected=history.filter(p=>p.kind==='input_track_fix');const coords=p=>[p.lng,p.lat]
  check(JSON.stringify(dots().map(l=>coords(l.getLatLng())))===JSON.stringify(expected.map(p=>[p.x,p.y])),'历史坐标/顺序被改动')
  check(lines().length===1&&lines()[0].getLatLngs().length===745,'观测线跨传送点或丢帧');passed.push('实录 745 点顺序与坐标一致，传送点不连入')
  trajectory=history.map(p=>({...p})); trajectory.find(p=>p.capture_timestamp===expected[300].capture_timestamp).break_before=true
  qc.setQueryData(['viewer',mid,runId],view());await wait(()=>lines().length===2,'显式缺口仍连线')
  check(lines().map(l=>l.getLatLngs().length).join(',')==='300,445'&&dots().length===745,'断段吞点或跨段');passed.push('插入缺口后分为 300 + 445，保留全部点')
  result.textContent='通过：'+passed.join('；')
}
run().catch(e=>{result.textContent='失败：'+e.message+'；已通过：'+passed.join('；');console.error(e)})
