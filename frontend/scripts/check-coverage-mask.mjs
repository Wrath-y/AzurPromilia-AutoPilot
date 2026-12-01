import { mkdir, readFile, writeFile } from 'node:fs/promises'
import ts from 'typescript'
import { transformWithEsbuild } from 'vite'
const source = await readFile(new URL('../src/features/map/coverage-mask.ts', import.meta.url), 'utf8')
const compiled = ts
  .transpileModule(source, { compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 } })
  .outputText.replace(/^export /gm, '')
const cases = `
const canvas=()=>{const c=document.createElement('canvas');c.width=128;c.height=128;return c}
const output=canvas(),mask=canvas(),tint=canvas()
const project=point=>({x:point.x+64,y:64-point.y})
const geometry={boundary:[[-60,-60],[60,-60],[60,60],[-60,60]],holes:[]}
const spec=(paths,radius=10,layer='coverage',color='#00ffff')=>({id:'test',paths,radius,layer,color})
const alpha=(x,y)=>output.getContext('2d').getImageData(x+64,64-y,1,1).data[3]
const assert=(value,message)=>{if(!value)throw new Error(message)}
let checks=0
const check=(value,message)=>{assert(value,message);checks++}
paintCoverage(output,mask,tint,[spec([[{x:-50,y:0},{x:50,y:0}],[{x:-50,y:6},{x:50,y:6}]],12)],geometry,project,1)
const single=alpha(0,-8),overlap=alpha(0,4)
check(single>=63&&single<=65,'单层覆盖alpha错误')
check(Math.abs(single-overlap)<=1,'同一组交叠区重复加深')
paintCoverage(output,mask,tint,[spec([[{x:-50,y:0},{x:50,y:0}]],12)],{...geometry,holes:[[[-4,-4],[4,-4],[4,4],[-4,4]]]},project,1)
check(alpha(0,0)===0,'禁区未裁剪')
check(alpha(10,0)>=63,'合法区被误删')
check(alpha(62,0)===0,'外边界之外仍有覆盖')
paintCoverage(output,mask,tint,[spec([[{x:-30,y:-30},{x:30,y:-30},{x:30,y:30},{x:-30,y:30},{x:-30,y:-30}]],8)],geometry,project,1)
check(alpha(0,0)===0,'闭合路径的未覆盖内部洞被错误填满')
check(alpha(30,0)>=63,'闭合路径覆盖丢失')
paintCoverage(output,mask,tint,[spec([[{x:-50,y:0},{x:-20,y:0}],[{x:20,y:0},{x:50,y:0}]],5,'estCoverage')],geometry,project,1)
check(alpha(0,0)===0,'断开实际分段被跨线连接')
paintCoverage(output,mask,tint,[spec([[{x:0,y:0}]],10)],geometry,project,1)
check(alpha(0,0)>=63&&alpha(20,0)===0,'独立实测点圆形覆盖错误')
paintCoverage(output,mask,tint,[spec([[{x:-10,y:0},{x:10,y:0}]],10)],geometry,project,1,1,{coverage:false})
check(alpha(0,0)===0,'图层关闭后仍绘制')
paintCoverage(output,mask,tint,[spec([[{x:-10,y:0},{x:10,y:0}]],10,'otherRoutes')],geometry,project,1)
check(alpha(0,0)===0,'其他路线未按默认关闭')
paintCoverage(output,mask,tint,[spec([[{x:-10,y:0},{x:10,y:0}]],10,'otherRoutes','#ff0000'),spec([[{x:-10,y:0},{x:10,y:0}]],10,'otherRoutes','#0000ff')],geometry,project,1,1,{otherRoutes:true})
check(alpha(0,0)>100&&alpha(0,0)<120,'不同颜色路线的独立图层混合错误')
paintCoverage(output,mask,tint,[spec([[{x:-60,y:0},{x:60,y:0}]],20)],{boundary:[[-50,-50],[50,-50],[50,50],[-50,50]],holes:[[[40,-10],[70,-10],[70,10],[40,10]]]},project,1)
check(alpha(60,0)===0,'越界禁区导致外边界重新填色')
paintCoverage(output,mask,tint,[spec([[{x:-50,y:0},{x:50,y:0}]],12)],{...geometry,holes:[[[-12,-4],[4,-4],[4,4],[-12,4]],[[-4,-4],[12,-4],[12,4],[-4,4]]]},project,1)
check(alpha(0,0)===0,'重叠禁区被奇偶规则抵消')
output.width=output.height=256
paintCoverage(output,mask,tint,[spec([[{x:-50,y:0},{x:50,y:0}]],12)],{...geometry,holes:[[[-4,-4],[4,-4],[4,4],[-4,4]]]},project,1,2)
check(output.getContext('2d').getImageData(128,128,1,1).data[3]===0,'高DPI禁区未裁剪')
check(output.getContext('2d').getImageData(148,128,1,1).data[3]>=63,'高DPI覆盖丢失')
output.width=output.height=128
paintCoverage(output,mask,tint,[spec([[{x:0,y:0},{x:0,y:0},{x:0,y:0}]],10)],geometry,project,1)
check(alpha(0,0)>=63&&alpha(12,0)===0,'重复零长度点必须仍保留圆盘')
paintCoverage(output,mask,tint,[spec([[{x:-40,y:0},{x:-20,y:0},{x:NaN,y:0},{x:20,y:0},{x:40,y:0}]],5)],geometry,project,1)
check(alpha(0,0)===0&&alpha(-30,0)>=63&&alpha(30,0)>=63,'无效坐标没有断开路径')
paintCoverage(output,mask,tint,[spec([[{x:-25,y:0},{x:0,y:0},{x:0,y:25}]],8)],geometry,project,1)
check(alpha(4,-4)>=63&&alpha(8,-8)===0,'圆头转角与圆盘并集不一致')
paintCoverage(output,mask,tint,[spec([[{x:0,y:0}]],0)],geometry,project,1)
check(alpha(0,0)===0,'零半径未被忽略')
paintCoverage(output,mask,tint,[spec([[{x:-20,y:0},{x:20,y:0},{x:-20,y:0}]],8)],geometry,project,1)
check(alpha(0,0)>=63&&alpha(0,0)<=65,'路径折返重复累积透明度')
const straight=Array.from({length:51},(_,i)=>({x:i-25,y:0}))
check(compactCoveragePath(straight).length===2,'共线同向轨迹没有压缩为端点')
const turn=[{x:-20,y:0},{x:0,y:0},{x:0,y:20}]
check(compactCoveragePath(turn).length===3,'几何拐角被压缩')
const reversal=[{x:0,y:0},{x:20,y:0},{x:0,y:0}]
check(compactCoveragePath(reversal).length===3,'折返路径被错误合并')
check(compactCoveragePath([{x:0,y:0},{x:NaN,y:0},{x:20,y:0}]).length===3,'非有限断段被压缩')
paintCoverage(output,mask,tint,[spec([straight],8)],geometry,project,1)
const before=output.getContext('2d').getImageData(0,0,128,128).data
paintCoverage(output,mask,tint,[spec([compactCoveragePath(straight)],8)],geometry,project,1)
const after=output.getContext('2d').getImageData(0,0,128,128).data
// 原生stroke在共线细分端点的抗锯齿量化不同；按预乘色和alpha校验，允许最多4/255边缘误差。
let equivalent=true
for(let i=0;i<before.length;i+=4){
  if(Math.abs(before[i+3]-after[i+3])>4)equivalent=false
  for(let channel=0;channel<3;channel++){
    if(Math.abs(before[i+channel]*before[i+3]/255-after[i+channel]*after[i+3]/255)>4)equivalent=false
  }
}
check(equivalent,'共线压缩的像素差超过原生抗锯齿量化边界')
return {checks,singleAlpha:single,overlapAlpha:overlap,holesAndClipping:true,segmentGaps:true,highDpi:true,roundStroke:true,collinear:true}
`
const browser = `async (page) => { return await page.evaluate(() => { ${compiled} ${cases} }); }`
const destination = new URL('../node_modules/.cache/coverage-browser-check.js', import.meta.url)
await mkdir(new URL('.', destination), { recursive: true })
const packed = (
  await transformWithEsbuild(`globalThis.__coveragePixelCheck=(${browser})`, 'coverage-check.js', {
    loader: 'js',
    minify: true,
    target: 'es2022',
  })
).code
  .trim()
  .replace(/;$/, '')
const encoded = Buffer.from(packed).toString('base64')
await writeFile(
  destination,
  `async (page) => { const run = eval(Buffer.from('${encoded}','base64').toString()); return await run(page); }`,
)
console.log(
  '已生成真实Canvas像素回归：frontend/node_modules/.cache/coverage-browser-check.js（需用Edge Playwright CLI执行，不冒称Node已完成像素验收）',
)
