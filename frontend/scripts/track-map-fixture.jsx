// 仅在 check-track-map 独立测试源使用；完整挂载 React、Leaflet、Canvas 及草稿/保存组件。
import { createRoot } from 'react-dom/client'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import L from 'leaflet'
import { MapView } from '@/features/map/MapView'
import { RouteList } from '@/features/patrol/RouteList'
import { useEngine } from '@/stores/engine'
import { RoutesPanel } from '@/features/routes/RoutesPanel'
import { TooltipProvider } from '@/components/ui/tooltip'
import { useRouteDraft } from '@/stores/routeDraft'
import { useUi } from '@/stores/ui'
import '@/index.css'
import 'leaflet/dist/leaflet.css'

// 隔离浏览器会在任务切后台时暂停 rAF；测试只驱动页面绘帧，不借用真实桌面或改变生产节拍。
window.requestAnimationFrame = cb => window.setTimeout(() => cb(performance.now()), 16)
window.cancelAnimationFrame = id => window.clearTimeout(id)
const point = (id,x,y,extra={}) => ({id,name:'',x,y,must_reach:false,altitude_seconds:0,ground_arrival:false,...extra})
const samples = [[0,-70,50],[.1,0,0],[.2,0,0],[.3,0,0],[.5,12,4],[.8,24,0],[3,60,0],[3.4,75,0]].map(([t,x,y],i)=>({t,x,y,heading:0,phase:i===7?'ground':'air',segment:1}))
const tp=point('tp',-90,0,{departure_ref:{kind:'teleport',map_id:'mock',x:-90,y:0}})
const original={id:'rec-fixture',name:'录制夹具',follow_mode:'recorded_path',
  input_track:{version:1,origin_policy:'stable_v1',samples,intervals:[{id:'w',key:'W',phase:'air',segment:1,start:.4,end:3.5}],turns:[],duration:3.5,turn_source:'raw_relative',issues:[]},
  waypoints:[tp,...[0,1,4,5,6,7].map(i=>point('w'+i,samples[i].x,i===4?10:samples[i].y,{track_t:samples[i].t,...(i===7?{ground_arrival:true,landing_seconds:.5}:{})}))]}
const ordinary={id:'ordinary',name:'普通夹具',waypoints:[point('a',-90,-40),point('b',-50,-40,{ground_arrival:true}),point('c',-30,-40)]}
const originalLines=[[[0,0],[12,10],[24,0]],[[60,0],[75,0]]], candidateLines=[[[0,0],[12,-12],[24,0]],[[60,0],[75,0]]]
let saved=structuredClone(original),writes=0,holdPreview=true,releasePreview
const store=()=>({active_route_id:original.id,routes:[saved,ordinary,legacy,confirmed]})
const geometry={id:'mock',name:'独立地图',revision:'mock',world_size:[220,220],spawns:[],teleports:[{name:'目录',x:-90,y:0}],bosses:[],boundary:[],holes:[]}
const legacy={...ordinary,id:'legacy',name:'旧录制夹具',follow_mode:'recorded_path'}
const confirmed={...original,id:'confirmed',name:'地面起飞录制',departure_input:'ground_space_confirmed',input_track:{...original.input_track,intervals:[
  {id:'first',key:'Space',start:.4,end:1.4,phase:'air',segment:1},
  ...original.input_track.intervals.map(e=>({...e,start:1.1})),{id:'climb',key:'Space',start:2,end:2.5,phase:'air',segment:1}]}}
let selection=[original.id],configWrites=0,refuse=false, air=907, holdCheck=false, releaseCheck=null,checks=0
const schema=()=>({map_id:'mock',ready:true,categories:[{items:[{key:'运行模式',value:'全地图巡航'},{key:'巡航航线',value:selection,options:store().routes.map(r=>r.id)},
  {key:'飞行速度(单位)',value:air},{key:'地面速度(单位)',value:0},{key:'米↔单位换算',value:3.28}]}]})
let permitted=false, simRecording={session_id:'test-only',map_id:'mock',status:'recording',stage:'夹具原始回执',elapsed:7,seq:1,points:[],heading:null,actions:[],issues:[],takeoff_mode:'长按空格',guide:{phase:'anchor',end_state:'none',phase_name:'ground'}}
const unexpected=[]
const nativeFetch=window.fetch.bind(window)
window.fetch=async(url,init={})=>{
  const path=new URL(url,location.href).pathname
  if(!path.startsWith('/api/')) return nativeFetch(url,init)
  let result
  if(path==='/api/maps') result={maps:[geometry]}
  else if(path.endsWith('/geometry')) result={map:geometry}
  else if(path.endsWith('/tiles')) result={available:false,state:'unavailable'}
  else if(path.endsWith('/viewer')) result={state:{coverage:{radius_units:1.8},planned_routes:[{...original,route_id:original.id}],trajectory:[],report_coverage:{radius_units:1.8},route_store:{active_route_id:null,routes:[]}}}
  else if(path.endsWith('/playback-check')) {
    checks++; const {route}=JSON.parse(init.body), speed=air
    if(holdCheck) await new Promise(resolve=>{releaseCheck=resolve})
    result={ok:true,valid:speed!==900,mode:route.input_track?'input_track':route.follow_mode??'waypoint',issues:speed===900?['速度测试阻断']:[],air_speed:speed,ground_speed:null,
      departure:route.departure_input?'首个 Space 是地面起飞':'未确认地面起飞',first_input:route.input_track?{key:route.input_track.intervals[0].key,at:.4,duration:1,w_overlap:.3}:null,duration:route.input_track?.duration??null,map_revision:'mock'}
  }
  else if(path.endsWith('/routes/validate')) result={valid:true,map_revision:'mock',issues:[]}
  else if(path.endsWith('/routes')) {
    if(init.method==='POST'){saved=JSON.parse(init.body).route;writes++}
    result={ok:true,readonly:false,route_store:store()}
  } else if(path.endsWith('/saved-shape')) {
    const {route}=JSON.parse(init.body)
    if(holdPreview) await new Promise(resolve=>{releasePreview=resolve})
    // 仅替代后端候选，不改原始样本；输入与绘线必须走真正的 React 状态转换。
    result={points:route.waypoints.map(p=>p.id==='w4'?{...p,y:-12}:p),moved:route.waypoints.some(p=>p.id==='w4'&&p.y!==-12)?1:0,removed:0,source_start:.1,locks:[]}
  } else if(path==='/api/health') result={ok:true,readonly:false,simulate:!permitted}
  else if(path==='/api/recording' && !init.method) result={ok:true,recording:simRecording}
  else if(path==='/api/config/schema') result=schema()
  else if(path==='/api/config' && init.method==='POST') {
    const v=JSON.parse(init.body); if(v.key!=='巡航航线'||JSON.stringify(v.value)!==JSON.stringify([confirmed.id]))throw Error('非法选择写入')
    configWrites++; if(!refuse) selection=v.value; result={ok:true,readonly:false,schema:schema()}
  }
  else if(path==='/api/layers') result={layers:[{key:'planned',color:'#06a85a',default:true},{key:'coverage',color:'#1234ff',default:true}],rainbow:['#e34a28']}
  else if(path.endsWith('/eggs')||path.endsWith('/sightings')) result={data:{groups:[]}}
  else {unexpected.push(path);return Response.json({ok:false,error:'未声明的测试请求'},{status:404})}
  return Response.json(result)
}
const client=new QueryClient({defaultOptions:{queries:{retry:false,refetchOnWindowFocus:false}}})
useEngine.setState({connected:true});useUi.setState({mapId:'mock',page:'patrol',panelOpen:true,routeMode:'edit',layerProfilePage:'patrol',layerProfiles:{},layers:{coverage:true,planned:true},runId:null,hoverRoute:null})
function Fixture(){const page=useUi(s=>s.page);return <QueryClientProvider client={client}><TooltipProvider><div style={{display:'flex',height:'calc(100dvh - 40px)',justifyContent:'flex-start'}}><div data-fixture-map style={{width:'min(720px,60vw)',minWidth:0,flexShrink:1}} ><MapView/></div><div style={{width:'min(400px,100vw)',flexShrink:0,minWidth:0}}>{page==='routes'?<RoutesPanel/>:page==='patrol'?<RouteList locked={false}/>:null}</div></div></TooltipProvider></QueryClientProvider>}
createRoot(document.getElementById('root')).render(<Fixture/>)
const result=document.getElementById('result'), passed=[]
result.style.cssText='display:block;max-height:36px;overflow:auto;font:12px/18px sans-serif'
const assert=(yes,msg)=>{if(!yes)throw Error(msg)}
const wait=async(fn,msg)=>{const t=performance.now();while(!fn()){if(performance.now()-t>5000) throw Error(msg);await new Promise(r=>setTimeout(r,20))}}
const button=text=>[...document.querySelectorAll('button')].find(e=>e.textContent.trim()===text)
const toggle=()=>[...document.querySelectorAll('label')].find(e=>e.textContent.trim()==='在主图对比')?.querySelector('input')
const map=()=>window.__kiboMap
const layers=()=>Object.values(map()?._layers??{})
const xy=p=>[p.lng,p.lat]
const lines=(color='#06a85a')=>layers().filter(l=>l instanceof L.Polyline && l.options.color===color).map(l=>l.getLatLngs().map(xy))
const dots=()=>layers().filter(l=>l instanceof L.CircleMarker&&l.options.fillColor==='#c084fc')
const eq=(a,b)=>JSON.stringify(a)===JSON.stringify(b)
const noCompare=()=>!dots().length&&!lines('#22d3ee').length
function alpha(x,y){const canvas=document.querySelector('.map-coverage-canvas');if(!canvas)return -1
  const p=map().latLngToContainerPoint([y,x]),c=canvas.getBoundingClientRect(),m=map().getContainer().getBoundingClientRect()
  const ix=Math.floor((p.x+m.left-c.left)*canvas.width/c.width),iy=Math.floor((p.y+m.top-c.top)*canvas.height/c.height)
  return canvas.getContext('2d').getImageData(ix,iy,1,1).data[3]}
const base=async(expected,label)=>{await wait(()=>eq(lines(),expected),label+'：Leaflet 折线错误 '+JSON.stringify(lines()));assert(noCompare(),label+'：多余对比层');passed.push(label)}
const band=async(y,label)=>{const values=()=>[alpha(12,y),alpha(12,y===10?-12:10),alpha(-45,0),alpha(-35,25),alpha(42,0)];try{await wait(()=>{const [on,...off]=values();return on>0&&off.every(n=>n===0)},label)}catch{throw Error(`${label}：像素 ${values()}，缩放 ${map().getZoom()}，图层 ${JSON.stringify(useUi.getState().layers)}，画布 ${document.querySelector('.map-coverage-canvas')?.width}`)}passed.push(label)}
const toPage=page=>useUi.getState().setPage(page)
const edit=()=>{useUi.getState().setLayer('coverage',true)}
const preview=()=>wait(()=>!!toggle()&&!button('应用去锯齿到草稿')?.disabled,'候选未就绪')
const compare=async()=>{toggle().click();await wait(()=>dots().length>0&&eq(lines('#22d3ee'),candidateLines),'显式对比未出现');assert(!dots().some(l=>l.getLatLng().lng<0),'对比误画准备帧');assert(document.querySelector('[aria-label="地图对比图例"]'),'主图无图例')}
async function run(){
  await base(originalLines,'巡航直接显示已保存航点，不连 TP、准备帧或采样缺口');await band(10,'巡航覆盖像素与保存几何一致')
  const hints=layers().map(l=>l.getTooltip?.()?.getContent()?.textContent).filter(Boolean)
  assert(['目录传送出发点','定位缺口后首点','落地等待'].every(text=>hints.some(h=>h.includes(text))),'巡航缺少目录、缺口或落地标记')
  await toPage('routes');edit();await wait(()=>releasePreview&&document.querySelector('[data-map-waypoint-id="tp"]'),'工作台未加载')
  await base(originalLines,'预览请求仍阻塞时编辑主图已正确');await band(10,'编辑计划带未连准备帧或 TP');assert(!document.querySelector('[data-map-waypoint-id="w0"]'),'准备帧误作编辑航点')
  holdPreview=false;releasePreview();await preview();assert(noCompare(),'工作台自动污染主图');await compare();await band(10,'显式对比不改变计划带');toggle().click();await wait(noCompare,'关闭对比未清理');await compare()
  useUi.getState().setPanelOpen(false);await wait(noCompare,'折叠工作台后残留对比');useUi.getState().setPanelOpen(true);await preview();assert(!toggle().checked,'展开工作台重开旧对比');passed.push('折叠/展开不复活对比');await compare()
  // 使用真实库选择后的安装入口，覆盖普通路线及参考覆盖的数据源。
  useRouteDraft.getState().install(ordinary);await base([[[-90,-40],[-50,-40]],[[-50,-40],[-30,-40]]],'切路清除对比，普通航点首段与陆行分段不变');useUi.getState().setLayer('otherRoutes',true)
  map().setView([0,0],0,{animate:false});await band(10,'其他航线覆盖也按录制分段');useUi.getState().setLayer('otherRoutes',false)
  useRouteDraft.getState().install(saved);await preview();await compare();await toPage('patrol');await base(originalLines,'离开工作台即恢复巡航且不残留对比')
  await toPage('routes');edit();await preview();assert(!toggle().checked,'重进工作台自动打开对比');await compare();button('应用去锯齿到草稿').click();await base(candidateLines,'应用只更新草稿并清除对比');await band(-12,'计划带随草稿移动');assert(writes===0&&saved.waypoints.find(p=>p.id==='w4').y===10,'应用写入航线库')
  await wait(()=>!button('撤销').disabled,'未记录撤销');button('撤销').click();await base(originalLines,'一次撤销恢复形状');await band(10,'一次撤销恢复覆盖');assert(!useRouteDraft.getState().dirty,'撤销未恢复已保存状态')
  button('重做').click();await base(candidateLines,'重做恢复草稿形状');button('保存航线').click();await wait(()=>writes===1&&!useRouteDraft.getState().dirty&&!useRouteDraft.getState().saving,'未收到保存回执');await toPage('patrol');await base(candidateLines,'保存后巡航采用保存回执，不受旧 viewer 影响');await band(-12,'保存后巡航覆盖来自新形状')
  await toPage('history');await wait(()=>eq(lines('var(--destructive)'),originalLines),'历史报告混用现行库或跨缺口绘线');await band(10,'历史计划带保留当时快照而不是新保存的航线')
  assert(eq(saved.input_track,original.input_track),'原始输入轨改变')
  await toPage('routes');useRouteDraft.getState().install(confirmed)
  const text=()=>document.querySelector('[data-route-workbench]')?.innerText??''
  const inspect=()=>[...document.querySelectorAll('summary')].find(e=>e.innerText.startsWith('执行准备'))
  await wait(()=>inspect()?.innerText.includes('尚未检查'),'未显示未检查状态');inspect().click();button('检查执行准备').click();await wait(()=>inspect()?.innerText.includes('现场待核'),'未使用只读检查回执')
  assert(text().includes('当前速度：空中 907 · 地面 未知'),'未使用本次有效速度');passed.push('地速未知不替代飞行速度，检查仍发往只读接口')
  const timeline=[...document.querySelectorAll('summary')].find(e=>e.innerText.includes('动作时间线'));timeline.click()
  const first=[...document.querySelectorAll('li')].find(e=>e.innerText.includes('地面起飞 · 首个 Space'))
  assert(first && !first.querySelector('button') && !first.innerText.includes('上升'),'首 Space 被当普通上升或允许缩短');assert(text().includes('0 至 0.5 秒'),'曲线计入地面起飞');passed.push('确认首键从缩短操作与累计曲线中排除')
  holdCheck=true;air=904;client.setQueryData(['config'],schema());await wait(()=>inspect().innerText.includes('需重新检查'),'旧结果未作废');assert(checks===1,'变化自动编译');button('检查执行准备').click();await wait(()=>releaseCheck,'未重查速度');assert(!inspect().innerText.includes('现场待核'),'复用旧绿灯')
  holdCheck=false;air=900;client.setQueryData(['config'],schema());await wait(()=>inspect().innerText.includes('需重新检查'),'未作废在途检查');button('检查执行准备').click();await wait(()=>inspect().innerText.includes('速度测试阻断'),'未显示真实阻断');releaseCheck();await new Promise(r=>setTimeout(r,80));assert(inspect().innerText.includes('速度测试阻断'),'迟到响应复活');passed.push('速度切换即时作废，过期成功不能覆盖新阻断')
  air=907;client.setQueryData(['config'],schema());useRouteDraft.getState().edit(r=>{r.name+='草稿'})
  await wait(()=>!button('仅选这条去巡航'),'脏草稿仍能单选');useRouteDraft.getState().undo();await wait(()=>button('仅选这条去巡航')&&!button('仅选这条去巡航').disabled,'已保存路线无法选择')
  selection=[];client.setQueryData(['config'],schema());refuse=true;button('仅选这条去巡航').click();await wait(()=>text().includes('读回未确认'),'无读回仍跳转');assert(useUi.getState().page==='routes' && !selection.length,'不应修改库或跳页');passed.push('配置写回OK但实际读回空集：留在编辑页且不启动')
  refuse=false;await wait(()=>!useRouteDraft.getState().saving && !button('仅选这条去巡航').disabled,'单选未解锁');button('仅选这条去巡航').click();await wait(()=>useUi.getState().page==='patrol','已核对选择未跳转');await wait(()=>document.querySelectorAll('[role=checkbox][aria-checked=true]').length===1,'巡航页未仅勾一条')
  assert(configWrites===2&&writes===1&&eq(selection,[confirmed.id])&&!unexpected.length,'出现多余写入或引擎调用：'+unexpected.join(','));passed.push('仅写单条配置，巡航页实读单选；零启动请求、零额外航线库写入')
  selection=[];client.setQueryData(['config'],schema());await wait(()=>document.body.innerText.includes('巡航航线 · 运行全库'),'空集语义不明确');passed.push('空勾选明确运行全库')
  await toPage('routes');permitted=true;client.setQueryData(['health'],{ok:true,readonly:false,simulate:false});useUi.getState().setRouteMode('record')
  const guide=()=>document.querySelector('[aria-label="录制下一步"]')?.innerText??''
  await wait(()=>guide().includes('等待确认玩家锚点'),'未展示锚点指引');assert(guide().includes('夹具原始回执'),'隐藏了服务端状态原因')
  for(const [phase,end,fragment,endText] of [['origin','none','等原点就绪',''],['ready','none','核对地面状态',''],['recording','held','继续手动操作','先松开所有按键'],['recording','pending_fix','继续手动操作','等待下一次定位'],['recording','covered','继续手动操作','不代表整轨可以复播'],['gap','none','缺口不是实测轨迹',''],['review','none','查看下方原因','']]){
    simRecording={...simRecording,seq:simRecording.seq+1,guide:{phase,end_state:end,phase_name:'ground'}};client.setQueryData(['manual-recording'],simRecording)
    await wait(()=>guide().includes(fragment)&&guide().includes(endText),'阶段与收尾提示不符 '+phase+end);assert(button('停止录制')&&!button('停止录制').disabled,'收尾状态锁住停止')
  }
  assert(!unexpected.length,'录制指引触发未知端点');passed.push('结构化录制阶段/三种收尾指引与原始原因匹配；停止始终可用、零录制命令')
  useUi.getState().setRouteMode('edit');useRouteDraft.getState().install(confirmed);await wait(()=>inspect()?.innerText.includes('尚未检查'),'展示状态未就绪');inspect().click();button('检查执行准备').click();await wait(()=>inspect()?.innerText.includes('现场待核'),'终页检查未就绪');const wrap=document.querySelector('[data-fixture-map]');Object.assign(wrap.style,{flex:'1 1 0',overflow:'hidden',position:'relative'});map().invalidateSize();result.textContent=`通过 ${passed.length} 项：${passed.join('；')}`

}
run().catch(e=>{result.textContent='失败：'+e.message+'；已完成：'+passed.join('；');console.error(e)})
