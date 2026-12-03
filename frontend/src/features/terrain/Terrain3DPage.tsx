import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { History, Mountain, Pause, Play, RotateCcw, SlidersHorizontal, X } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Switch } from '@/components/ui/switch'
import { Segmented } from '@/components/ui/segmented'
import { api } from '@/lib/api'
import { useConfigItem, useEggs, useGeometry, useMaps, useOfficialPoints, useReports, useRoutes, useSightings, useViewer } from '@/lib/queries'
import { useRouteDraft } from '@/stores/routeDraft'
import { useUi } from '@/stores/ui'
import type { Discovery, ElevationField, Route, TrajectoryPoint } from '@/lib/types'
import {
  buildRouteElevationProfile,
  decodeTerrainHeightmap,
  sampleElevation,
  sampleTerrainHeightmap,
  type RouteProfilePoint,
} from '@/features/map/elevation-utils'
import { displaySpawns } from '@/features/map/habitat-species'
import { portraitSource } from '@/features/map/portraits'

interface ActualTrackPoint {
  x: number
  y: number
  flightAlt: number
  groundAlt: number
  breakBefore: boolean
  timestamp?: number
  runId?: string
}

interface DiagRay2D {
  px: number; py: number; pz: number
  tx: number; ty: number; tz: number
  bearingDeg: number
  radiusM: number
  isEgg: boolean
  t?: number
}

interface DiagRay3D {
  px: number; py: number; pz: number
  tx: number; ty: number; tz: number
  tGroundZ: number
  isEgg: boolean
  t?: number
}

interface DiagPoint {
  x: number; y: number; z: number; groundZ: number
  kind: 'confirmed_2d' | 'confirmed_3d' | 'suspected' | 'egg'
  isEgg: boolean
  suspected: boolean
  label?: string
  t?: number
}

interface ReplayDiagnostics {
  rays2D: DiagRay2D[]
  rays3D: DiagRay3D[]
  points: DiagPoint[]
}

type ViewMode = '3d' | 'both' | '2d'
type ScopeMode = 'route' | 'full'
type AltMode = 'route' | 'flat'

interface Point3DMarker {
  x: number
  y: number
  z: number
  kind: 'kibo' | 'egg'
  covered: boolean
}

interface MeshData {
  bounds: [number, number, number, number]
  cols: number
  rows: number
  altMin: number
  altMax: number
  grid: number[][]
  unitsPerMeter: number
  sourceLabel: string
}

function sampleMesh(m: MeshData, wx: number, wy: number): number {
  const [xMin, yMin, xMax, yMax] = m.bounds
  const fx = ((wx - xMin) / Math.max(1e-6, xMax - xMin)) * (m.cols - 1)
  const fy = ((yMax - wy) / Math.max(1e-6, yMax - yMin)) * (m.rows - 1)
  const c0 = Math.max(0, Math.min(m.cols - 1, Math.floor(fx)))
  const r0 = Math.max(0, Math.min(m.rows - 1, Math.floor(fy)))
  const c1 = Math.min(m.cols - 1, c0 + 1)
  const r1 = Math.min(m.rows - 1, r0 + 1)
  const tx = Math.max(0, Math.min(1, fx - c0))
  const ty = Math.max(0, Math.min(1, fy - r0))
  const v00 = m.grid[r0][c0]
  const v10 = m.grid[r0][c1]
  const v01 = m.grid[r1][c0]
  const v11 = m.grid[r1][c1]
  return (v00 * (1 - tx) + v10 * tx) * (1 - ty) + (v01 * (1 - tx) + v11 * tx) * ty
}

function elevationRgb(t: number): [number, number, number] {
  const c = Math.max(0, Math.min(1, t))
  if (c < 0.35) {
    const k = c / 0.35
    return [Math.round(34 + k * 70), Math.round(160 + k * 50), Math.round(140 - k * 55)]
  }
  if (c < 0.7) {
    const k = (c - 0.35) / 0.35
    return [Math.round(104 + k * 140), Math.round(210 - k * 55), Math.round(85 - k * 45)]
  }
  const k = (c - 0.7) / 0.3
  return [Math.round(244 - k * 20), Math.round(155 - k * 105), Math.round(40 + k * 10)]
}

function mat4Mul(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(16)
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c * 4 + r] =
        a[0 * 4 + r] * b[c * 4 + 0] +
        a[1 * 4 + r] * b[c * 4 + 1] +
        a[2 * 4 + r] * b[c * 4 + 2] +
        a[3 * 4 + r] * b[c * 4 + 3]
    }
  }
  return out
}

function mat4Perspective(fovRad: number, aspect: number, near: number, far: number): Float32Array {
  const f = 1 / Math.tan(fovRad / 2)
  const nf = 1 / (near - far)
  const out = new Float32Array(16)
  out[0] = f / aspect
  out[5] = f
  out[10] = (far + near) * nf
  out[11] = -1
  out[14] = 2 * far * near * nf
  return out
}

function mat4LookAt(eye: [number, number, number], target: [number, number, number]): Float32Array {
  let zx = eye[0] - target[0]
  let zy = eye[1] - target[1]
  let zz = eye[2] - target[2]
  const zl = Math.hypot(zx, zy, zz) || 1
  zx /= zl; zy /= zl; zz /= zl
  let xx = 1 * zz - 0 * zy
  let xy = 0 * zx - 0 * zz
  let xz = 0 * zy - 1 * zx
  const xl = Math.hypot(xx, xy, xz) || 1
  xx /= xl; xy /= xl; xz /= xl
  const yx = zy * xz - zz * xy
  const yy = zz * xx - zx * xz
  const yz = zx * xy - zy * xx
  const out = new Float32Array(16)
  out[0] = xx; out[1] = yx; out[2] = zx; out[3] = 0
  out[4] = xy; out[5] = yy; out[6] = zy; out[7] = 0
  out[8] = xz; out[9] = yz; out[10] = zz; out[11] = 0
  out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2])
  out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2])
  out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2])
  out[15] = 1
  return out
}

function compileShader(gl: WebGLRenderingContext, type: number, src: string): WebGLShader {
  const s = gl.createShader(type)!
  gl.shaderSource(s, src)
  gl.compileShader(s)
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    throw new Error(gl.getShaderInfoLog(s) || 'shader compile error')
  }
  return s
}

function createProgram(gl: WebGLRenderingContext, vsSrc: string, fsSrc: string): WebGLProgram {
  const p = gl.createProgram()!
  gl.attachShader(p, compileShader(gl, gl.VERTEX_SHADER, vsSrc))
  gl.attachShader(p, compileShader(gl, gl.FRAGMENT_SHADER, fsSrc))
  gl.linkProgram(p)
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
    throw new Error(gl.getProgramInfoLog(p) || 'program link error')
  }
  return p
}

function Terrain3DView({
  mesh,
  textureImg,
  samples,
  actualTrack,
  markers,
  diagnostics,
  scanRadiusM,
  showCorridor,
  showGroundSlice,
  showActualTrack,
  showActualCoverage,
  showReplayDiag,
  replayOpen,
  replayProgress,
  replayPlaying,
  replaySpeed,
  onToggleReplayPlay,
  onChangeReplayProgress,
  onChangeReplaySpeed,
  exaggeration,
  tintBlend,
  resetTick,
  onPerf,
  overlayControls,
}: {
  mesh: MeshData
  textureImg: HTMLImageElement | null
  samples: RouteProfilePoint[]
  actualTrack: ActualTrackPoint[]
  markers: Point3DMarker[]
  diagnostics: ReplayDiagnostics
  scanRadiusM: number
  showCorridor: boolean
  showGroundSlice: boolean
  showActualTrack: boolean
  showActualCoverage: boolean
  showReplayDiag: boolean
  replayOpen: boolean
  replayProgress: number
  replayPlaying: boolean
  replaySpeed: number
  onToggleReplayPlay: () => void
  onChangeReplayProgress: (p: number) => void
  onChangeReplaySpeed: (s: number) => void
  exaggeration: number
  tintBlend: number
  resetTick: number
  onPerf: (fps: number, ms: number) => void
  overlayControls?: React.ReactNode
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const hudCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const badgeIconsRef = useRef<{ special: HTMLImageElement | null; egg: HTMLImageElement | null }>({
    special: null,
    egg: null,
  })
  const camRef = useRef({ yaw: -0.68, pitch: 0.62, dist: 2.05, panX: 0, panZ: 0 })
  const stateRef = useRef({
    samples, actualTrack, markers, diagnostics, scanRadiusM,
    showCorridor, showGroundSlice, showActualTrack, showActualCoverage,
    showReplayDiag, replayOpen, replayProgress,
    exaggeration, tintBlend,
  })
  stateRef.current = {
    samples, actualTrack, markers, diagnostics, scanRadiusM,
    showCorridor, showGroundSlice, showActualTrack, showActualCoverage,
    showReplayDiag, replayOpen, replayProgress,
    exaggeration, tintBlend,
  }

  useEffect(() => {
    let alive = true
    for (const key of ['special', 'egg'] as const) {
      void portraitSource(key).then((url) => {
        if (!alive || !url) return
        const img = new Image()
        img.crossOrigin = 'anonymous'
        img.onload = () => {
          if (alive) badgeIconsRef.current[key] = img
        }
        img.src = url
      })
    }
    return () => { alive = false }
  }, [])

  useEffect(() => {
    camRef.current = { yaw: -0.68, pitch: 0.62, dist: 2.05, panX: 0, panZ: 0 }
  }, [resetTick, mesh])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const gl = canvas.getContext('webgl', { antialias: true, alpha: false, stencil: true })
    if (!gl) return

    const [xMin, yMin, xMax, yMax] = mesh.bounds
    const spanX = (xMax - xMin) / mesh.unitsPerMeter
    const spanY = (yMax - yMin) / mesh.unitsPerMeter
    const maxSpan = Math.max(spanX, spanY, 1)
    const sx = (spanX / maxSpan) * 2.0
    const sz = (spanY / maxSpan) * 2.0
    const altScaleBase = 2.0 / maxSpan
    const altSpan = Math.max(1, mesh.altMax - mesh.altMin)

    const to3D = (wx: number, wy: number, alt: number, exag: number): [number, number, number] => {
      const u = (wx - xMin) / Math.max(1e-6, xMax - xMin)
      const v = (yMax - wy) / Math.max(1e-6, yMax - yMin)
      const x = (u - 0.5) * sx
      const z = (v - 0.5) * sz
      const y = (alt - mesh.altMin) * altScaleBase * exag
      return [x, y, z]
    }

    const terrainProg = createProgram(
      gl,
      `attribute vec3 aPos;
       attribute vec3 aNorm;
       attribute vec2 aUv;
       attribute vec3 aTint;
       uniform mat4 uMvp;
       varying vec2 vUv;
       varying vec3 vNorm;
       varying vec3 vTint;
       void main() {
         vUv = aUv;
         vNorm = aNorm;
         vTint = aTint;
         gl_Position = uMvp * vec4(aPos, 1.0);
       }`,
      `precision mediump float;
       uniform sampler2D uTex;
       uniform float uHasTex;
       uniform float uTintBlend;
       varying vec2 vUv;
       varying vec3 vNorm;
       varying vec3 vTint;
       void main() {
         vec3 n = normalize(vNorm);
         vec3 light = normalize(vec3(0.45, 0.82, 0.35));
         float diff = 0.42 + 0.58 * max(dot(n, light), 0.0);
         vec3 baseCol = uHasTex > 0.5 ? texture2D(uTex, vUv).rgb : vTint;
         vec3 col = mix(baseCol, vTint, uTintBlend) * diff;
         gl_FragColor = vec4(col, 1.0);
       }`,
    )

    const lineProg = createProgram(
      gl,
      `attribute vec3 aPos;
       attribute vec3 aCol;
       uniform mat4 uMvp;
       varying vec3 vCol;
       void main() {
         vCol = aCol;
         gl_PointSize = 7.0;
         gl_Position = uMvp * vec4(aPos, 1.0);
       }`,
      `precision mediump float;
       varying vec3 vCol;
       void main() {
         gl_FragColor = vec4(vCol, 1.0);
       }`,
    )

    const alphaProg = createProgram(
      gl,
      `attribute vec3 aPos;
       attribute vec4 aCol;
       uniform mat4 uMvp;
       varying vec4 vCol;
       void main() {
         vCol = aCol;
         gl_Position = uMvp * vec4(aPos, 1.0);
       }`,
      `precision mediump float;
       varying vec4 vCol;
       void main() {
         gl_FragColor = vCol;
       }`,
    )

    // 菲涅尔边缘高亮着色器：无网格线条，中间通透、通道外轮廓自然发光，层次分明
    const corridorProg = createProgram(
      gl,
      `attribute vec3 aPos;
       attribute vec3 aNorm;
       attribute vec4 aCol;
       uniform mat4 uMvp;
       varying vec3 vWorldPos;
       varying vec3 vNorm;
       varying vec4 vCol;
       void main() {
         vWorldPos = aPos;
         vNorm = aNorm;
         vCol = aCol;
         gl_Position = uMvp * vec4(aPos, 1.0);
       }`,
      `precision mediump float;
       uniform vec3 uCamPos;
       varying vec3 vWorldPos;
       varying vec3 vNorm;
       varying vec4 vCol;
       void main() {
         vec3 n = normalize(vNorm);
         vec3 v = normalize(uCamPos - vWorldPos);
         float ndotv = clamp(abs(dot(n, v)), 0.0, 1.0);
         float rim = pow(1.0 - ndotv, 1.9);
         vec3 light = normalize(vec3(0.45, 0.85, 0.35));
         float shade = 0.72 + 0.28 * abs(dot(n, light));
         vec3 edgeCol = min(vec3(1.0), vCol.rgb * 1.35 + vec3(0.16));
         vec3 rgb = mix(vCol.rgb * shade, edgeCol, rim * 0.88);
         float alpha = clamp(vCol.a * (0.30 + 2.8 * rim), 0.04, 0.72);
         gl_FragColor = vec4(rgb, alpha);
       }`,
    )

    const markerProg = createProgram(
      gl,
      `attribute vec3 aPos;
       attribute vec4 aCol;
       attribute float aSize;
       uniform mat4 uMvp;
       varying vec4 vCol;
       void main() {
         vCol = aCol;
         gl_PointSize = aSize;
         gl_Position = uMvp * vec4(aPos, 1.0);
       }`,
      `precision mediump float;
       varying vec4 vCol;
       void main() {
         vec2 d = gl_PointCoord - vec2(0.5);
         float r = length(d);
         if (r > 0.5) discard;
         float border = smoothstep(0.36, 0.48, r);
         vec3 rgb = mix(vCol.rgb, vec3(0.05, 0.08, 0.12), border * 0.85);
         gl_FragColor = vec4(rgb, vCol.a);
       }`,
    )

    const { cols, rows } = mesh
    const vertCount = cols * rows
    const posArr = new Float32Array(vertCount * 3)
    const normArr = new Float32Array(vertCount * 3)
    const uvArr = new Float32Array(vertCount * 2)
    const tintArr = new Float32Array(vertCount * 3)

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const idx = r * cols + c
        uvArr[idx * 2] = c / (cols - 1)
        uvArr[idx * 2 + 1] = r / (rows - 1)
        const alt = mesh.grid[r][c]
        const [tr, tg, tb] = elevationRgb((alt - mesh.altMin) / altSpan)
        tintArr[idx * 3] = tr / 255
        tintArr[idx * 3 + 1] = tg / 255
        tintArr[idx * 3 + 2] = tb / 255
      }
    }

    const indices: number[] = []
    for (let r = 0; r < rows - 1; r++) {
      for (let c = 0; c < cols - 1; c++) {
        const i0 = r * cols + c
        const i1 = i0 + 1
        const i2 = i0 + cols
        const i3 = i2 + 1
        indices.push(i0, i2, i1, i1, i2, i3)
      }
    }
    const indexArr = new Uint16Array(indices)

    const posBuf = gl.createBuffer()!
    const normBuf = gl.createBuffer()!
    const uvBuf = gl.createBuffer()!
    const tintBuf = gl.createBuffer()!
    const idxBuf = gl.createBuffer()!
    const linePosBuf = gl.createBuffer()!
    const lineColBuf = gl.createBuffer()!
    const wpPosBuf = gl.createBuffer()!
    const wpColBuf = gl.createBuffer()!
    const slicePosBuf = gl.createBuffer()!
    const sliceColBuf = gl.createBuffer()!
    const tubePosBuf = gl.createBuffer()!
    const tubeNormBuf = gl.createBuffer()!
    const tubeColBuf = gl.createBuffer()!
    const actLinePosBuf = gl.createBuffer()!
    const actLineColBuf = gl.createBuffer()!
    const actSlicePosBuf = gl.createBuffer()!
    const actSliceColBuf = gl.createBuffer()!
    const actTubePosBuf = gl.createBuffer()!
    const actTubeNormBuf = gl.createBuffer()!
    const actTubeColBuf = gl.createBuffer()!
    const mkPosBuf = gl.createBuffer()!
    const mkColBuf = gl.createBuffer()!
    const mkSizeBuf = gl.createBuffer()!
    const diagLinePosBuf = gl.createBuffer()!
    const diagLineColBuf = gl.createBuffer()!
    const diagFanPosBuf = gl.createBuffer()!
    const diagFanColBuf = gl.createBuffer()!
    const diagPtPosBuf = gl.createBuffer()!
    const diagPtColBuf = gl.createBuffer()!
    const diagPtSizeBuf = gl.createBuffer()!

    gl.bindBuffer(gl.ARRAY_BUFFER, uvBuf)
    gl.bufferData(gl.ARRAY_BUFFER, uvArr, gl.STATIC_DRAW)
    gl.bindBuffer(gl.ARRAY_BUFFER, tintBuf)
    gl.bufferData(gl.ARRAY_BUFFER, tintArr, gl.STATIC_DRAW)
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf)
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indexArr, gl.STATIC_DRAW)

    const tex = gl.createTexture()!
    let hasTex = 0
    if (textureImg) {
      gl.bindTexture(gl.TEXTURE_2D, tex)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR)
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, textureImg)
      hasTex = 1
    }

    let builtExag = -1
    let builtSamples: RouteProfilePoint[] | null = null
    let builtActual: ActualTrackPoint[] | null = null
    let builtMarkers: Point3DMarker[] | null = null
    let builtDiag: ReplayDiagnostics | null = null
    let builtReplayKey = ''
    let builtRadius = -1
    let lineVertCount = 0
    let wpVertCount = 0
    let sliceVertCount = 0
    let tubeVertCount = 0
    let actLineVertCount = 0
    let actSliceVertCount = 0
    let actTubeVertCount = 0
    let mkVertCount = 0
    let diagLineVertCount = 0
    let diagFanVertCount = 0
    let diagPtVertCount = 0

    const rebuildGeometry = (
      exag: number,
      pts: RouteProfilePoint[],
      actPts: ActualTrackPoint[],
      mks: Point3DMarker[],
      diag: ReplayDiagnostics,
      rScanM: number,
      replayOn: boolean,
      replayProg: number,
    ) => {
      const exagChanged = exag !== builtExag
      const radiusChanged = rScanM !== builtRadius
      if (exagChanged) {
        builtExag = exag
        for (let r = 0; r < rows; r++) {
          const v = r / (rows - 1)
          const z = (v - 0.5) * sz
          for (let c = 0; c < cols; c++) {
            const u = c / (cols - 1)
            const x = (u - 0.5) * sx
            const y = (mesh.grid[r][c] - mesh.altMin) * altScaleBase * exag
            const idx = (r * cols + c) * 3
            posArr[idx] = x; posArr[idx + 1] = y; posArr[idx + 2] = z
          }
        }
        for (let r = 0; r < rows; r++) {
          const rm = Math.max(0, r - 1), rp = Math.min(rows - 1, r + 1)
          for (let c = 0; c < cols; c++) {
            const cm = Math.max(0, c - 1), cp = Math.min(cols - 1, c + 1)
            const iL = (r * cols + cm) * 3, iR = (r * cols + cp) * 3
            const iU = (rm * cols + c) * 3, iD = (rp * cols + c) * 3
            const dxX = posArr[iR] - posArr[iL], dxY = posArr[iR + 1] - posArr[iL + 1], dxZ = posArr[iR + 2] - posArr[iL + 2]
            const dzX = posArr[iD] - posArr[iU], dzY = posArr[iD + 1] - posArr[iU + 1], dzZ = posArr[iD + 2] - posArr[iU + 2]
            let nx = dzY * dxZ - dzZ * dxY
            let ny = dzZ * dxX - dzX * dxZ
            let nz = dzX * dxY - dzY * dxX
            if (ny < 0) { nx = -nx; ny = -ny; nz = -nz }
            const nl = Math.hypot(nx, ny, nz) || 1
            const idx = (r * cols + c) * 3
            normArr[idx] = nx / nl; normArr[idx + 1] = ny / nl; normArr[idx + 2] = nz / nl
          }
        }
        gl.bindBuffer(gl.ARRAY_BUFFER, posBuf)
        gl.bufferData(gl.ARRAY_BUFFER, posArr, gl.DYNAMIC_DRAW)
        gl.bindBuffer(gl.ARRAY_BUFFER, normBuf)
        gl.bufferData(gl.ARRAY_BUFFER, normArr, gl.DYNAMIC_DRAW)
      }

      if (pts !== builtSamples || exagChanged || radiusChanged) {
        builtSamples = pts
        builtRadius = rScanM
        const lPos: number[] = []
        const lCol: number[] = []
        const wPos: number[] = []
        const wCol: number[] = []
        const sPos: number[] = []
        const sCol: number[] = []
        const tPos: number[] = []
        const tNorm: number[] = []
        const tCol: number[] = []

        const unitNorm = (p: [number, number, number], c: [number, number, number]): [number, number, number] => {
          const dx = p[0] - c[0], dy = p[1] - c[1], dz = p[2] - c[2]
          const l = Math.hypot(dx, dy, dz) || 1
          return [dx / l, dy / l, dz / l]
        }

        for (let i = 0; i < pts.length - 1; i++) {
          const a = pts[i]
          const b = pts[i + 1]
          const danger = a.flightAlt < a.groundAlt + 6 || b.flightAlt < b.groundAlt + 6
          const cr = danger ? 0.98 : 0.22
          const cg = danger ? 0.26 : 0.84
          const cb = danger ? 0.26 : 0.98
          const ga = sampleMesh(mesh, a.x, a.y)
          const gb = sampleMesh(mesh, b.x, b.y)
          const p0 = to3D(a.x, a.y, Math.max(a.flightAlt, ga + 2.6), exag)
          const p1 = to3D(b.x, b.y, Math.max(b.flightAlt, gb + 2.6), exag)
          lPos.push(...p0, ...p1)
          lCol.push(cr, cg, cb, cr, cg, cb)
        }

        for (const pt of pts) {
          if (pt.wpIndex === null) continue
          const isTp = pt.wpIndex === 0
          const gm = sampleMesh(mesh, pt.x, pt.y)
          const pGround = to3D(pt.x, pt.y, gm + 0.5, exag)
          const pAir = to3D(pt.x, pt.y, Math.max(pt.flightAlt, gm + 3.0), exag)
          const cr = isTp ? 0.2 : 0.96
          const cg = isTp ? 0.94 : 0.72
          const cb = isTp ? 0.55 : 0.2
          lPos.push(...pGround, ...pAir)
          lCol.push(cr, cg, cb, cr, cg, cb)
          wPos.push(...pAir)
          wCol.push(cr, cg, cb)
        }

        // Build 3D spherical scan corridor + terrain-hugging ground intersection slice
        if (pts.length >= 2 && rScanM > 1) {
          const stride = Math.max(1, Math.floor(pts.length / 110))
          const ringPts: RouteProfilePoint[] = []
          for (let i = 0; i < pts.length; i += stride) ringPts.push(pts[i])
          if (ringPts[ringPts.length - 1] !== pts[pts.length - 1]) ringPts.push(pts[pts.length - 1])

          const upm = mesh.unitsPerMeter
          const SEG = 18
          const SLICE_W = 6 // 7 samples across ground slice width
          const tubeRings: [number, number, number][][] = []
          const tubeNormRings: [number, number, number][][] = []
          const sliceTopRows: [number, number, number][][] = []
          const sliceBotRows: [number, number, number][][] = []
          const SLICE_THICK_M = 3.2 // slight thickness so ground slice stands out clearly

          for (let i = 0; i < ringPts.length; i++) {
            const p = ringPts[i]
            const prev = ringPts[Math.max(0, i - 1)]
            const next = ringPts[Math.min(ringPts.length - 1, i + 1)]
            let tx = next.x - prev.x
            let ty = next.y - prev.y
            const tl = Math.hypot(tx, ty) || 1
            tx /= tl; ty /= tl
            const nx = -ty
            const ny = tx
            const fAlt = Math.max(p.flightAlt, p.groundAlt + 1.2)
            const center3 = to3D(p.x, p.y, fAlt, exag)

            // Tube ring (3D sphere cross-section perpendicular to flight heading)
            const ring: [number, number, number][] = []
            const nRing: [number, number, number][] = []
            for (let k = 0; k < SEG; k++) {
              const ang = (k / SEG) * Math.PI * 2
              const ca = Math.cos(ang)
              const sa = Math.sin(ang)
              const wx = p.x + nx * (ca * rScanM * upm)
              const wy = p.y + ny * (ca * rScanM * upm)
              const wz = fAlt + sa * rScanM
              const pt3 = to3D(wx, wy, wz, exag)
              ring.push(pt3)
              nRing.push(unitNorm(pt3, center3))
            }
            tubeRings.push(ring)
            tubeNormRings.push(nRing)

            // Ground intersection slice row: R_g = sqrt(max(0, R^2 - AGL^2))
            const agl = Math.max(0, fAlt - p.groundAlt)
            const rgM = agl < rScanM ? Math.sqrt(rScanM * rScanM - agl * agl) : 0
            const topRow: [number, number, number][] = []
            const botRow: [number, number, number][] = []
            for (let j = 0; j <= SLICE_W; j++) {
              const frac = (j / SLICE_W) * 2 - 1 // -1 .. +1
              const wx = p.x + nx * (frac * rgM * upm)
              const wy = p.y + ny * (frac * rgM * upm)
              const gz = sampleMesh(mesh, wx, wy)
              topRow.push(to3D(wx, wy, gz + 0.8 + SLICE_THICK_M, exag))
              botRow.push(to3D(wx, wy, gz + 0.8, exag))
            }
            sliceTopRows.push(topRow)
            sliceBotRows.push(botRow)
          }

          // Helper: push a smooth 3D sphere at (cx, cy, cz) for seamless corners & end-caps
          const pushSphere = (cx: number, cy: number, cz: number, rM: number) => {
            const LAT = 8, LON = 18
            const c3 = to3D(cx, cy, cz, exag)
            for (let i = 0; i < LAT; i++) {
              const phi0 = (i / LAT) * Math.PI - Math.PI / 2
              const phi1 = ((i + 1) / LAT) * Math.PI - Math.PI / 2
              for (let j = 0; j < LON; j++) {
                const th0 = (j / LON) * Math.PI * 2
                const th1 = ((j + 1) / LON) * Math.PI * 2
                const vtx = (phi: number, th: number) => to3D(
                  cx + Math.cos(phi) * Math.cos(th) * rM * upm,
                  cy + Math.cos(phi) * Math.sin(th) * rM * upm,
                  cz + Math.sin(phi) * rM,
                  exag,
                )
                const a = vtx(phi0, th0), b = vtx(phi0, th1), c = vtx(phi1, th0), d = vtx(phi1, th1)
                const na = unitNorm(a, c3), nb = unitNorm(b, c3), nc = unitNorm(c, c3), nd = unitNorm(d, c3)
                tPos.push(...a, ...c, ...b, ...b, ...c, ...d)
                tNorm.push(...na, ...nc, ...nb, ...nb, ...nc, ...nd)
                for (let v = 0; v < 6; v++) tCol.push(0.22, 0.78, 0.98, 0.22)
              }
            }
          }

          // Connect tube rings (uniform sky-cyan with Fresnel rim normals, stencil buffer eliminates overlap)
          for (let i = 0; i < tubeRings.length - 1; i++) {
            const r0 = tubeRings[i], r1 = tubeRings[i + 1]
            const n0 = tubeNormRings[i], n1 = tubeNormRings[i + 1]
            for (let k = 0; k < SEG; k++) {
              const kn = (k + 1) % SEG
              const a = r0[k], b = r0[kn], c = r1[k], d = r1[kn]
              const na = n0[k], nb = n0[kn], nc = n1[k], nd = n1[kn]
              tPos.push(...a, ...c, ...b, ...b, ...c, ...d)
              tNorm.push(...na, ...nc, ...nb, ...nb, ...nc, ...nd)
              for (let v = 0; v < 6; v++) tCol.push(0.22, 0.78, 0.98, 0.22)
            }
          }
          // Add smooth sphere caps at waypoints & ends (stencil-unioned, zero double-blend!)
          for (const p of pts) {
            if (p.wpIndex !== null) {
              pushSphere(p.x, p.y, Math.max(p.flightAlt, p.groundAlt + 1.2), rScanM)
            }
          }

          // Connect ground slice top surface + thin outer side walls (same sky-cyan, single uniform color)
          for (let i = 0; i < sliceTopRows.length - 1; i++) {
            const t0 = sliceTopRows[i], t1 = sliceTopRows[i + 1]
            const b0 = sliceBotRows[i], b1 = sliceBotRows[i + 1]
            for (let j = 0; j < SLICE_W; j++) {
              sPos.push(...t0[j], ...t1[j], ...t0[j + 1], ...t0[j + 1], ...t1[j], ...t1[j + 1])
              for (let v = 0; v < 6; v++) sCol.push(0.22, 0.78, 0.98, 0.34)
            }
            // Left & right thickness walls
            sPos.push(...b0[0], ...b1[0], ...t0[0], ...t0[0], ...b1[0], ...t1[0])
            sPos.push(...t0[SLICE_W], ...t1[SLICE_W], ...b0[SLICE_W], ...b0[SLICE_W], ...t1[SLICE_W], ...b1[SLICE_W])
            for (let v = 0; v < 12; v++) sCol.push(0.22, 0.78, 0.98, 0.34)
          }

          // Smooth circular ground-slice disks at every waypoint & end (stencil-unioned!)
          for (const p of pts) {
            if (p.wpIndex === null) continue
            const fAlt = Math.max(p.flightAlt, p.groundAlt + 1.2)
            const agl = Math.max(0, fAlt - p.groundAlt)
            const rgM = agl < rScanM ? Math.sqrt(rScanM * rScanM - agl * agl) : 0
            if (rgM > 2) {
              const cz = sampleMesh(mesh, p.x, p.y)
              const cTop = to3D(p.x, p.y, cz + 0.8 + SLICE_THICK_M, exag)
              const DSEG = 20
              for (let k = 0; k < DSEG; k++) {
                const a0 = (k / DSEG) * Math.PI * 2
                const a1 = ((k + 1) / DSEG) * Math.PI * 2
                const x0 = p.x + Math.cos(a0) * rgM * upm, y0 = p.y + Math.sin(a0) * rgM * upm
                const x1 = p.x + Math.cos(a1) * rgM * upm, y1 = p.y + Math.sin(a1) * rgM * upm
                const g0 = sampleMesh(mesh, x0, y0), g1 = sampleMesh(mesh, x1, y1)
                const p0t = to3D(x0, y0, g0 + 0.8 + SLICE_THICK_M, exag)
                const p1t = to3D(x1, y1, g1 + 0.8 + SLICE_THICK_M, exag)
                const p0b = to3D(x0, y0, g0 + 0.8, exag)
                const p1b = to3D(x1, y1, g1 + 0.8, exag)
                sPos.push(...cTop, ...p0t, ...p1t)
                sPos.push(...p0b, ...p1b, ...p0t, ...p0t, ...p1b, ...p1t)
                for (let v = 0; v < 9; v++) sCol.push(0.22, 0.78, 0.98, 0.34)
              }
            }
          }
        }

        lineVertCount = lPos.length / 3
        wpVertCount = wPos.length / 3
        sliceVertCount = sPos.length / 3
        tubeVertCount = tPos.length / 3
        gl.bindBuffer(gl.ARRAY_BUFFER, linePosBuf)
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(lPos), gl.DYNAMIC_DRAW)
        gl.bindBuffer(gl.ARRAY_BUFFER, lineColBuf)
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(lCol), gl.DYNAMIC_DRAW)
        gl.bindBuffer(gl.ARRAY_BUFFER, wpPosBuf)
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(wPos), gl.DYNAMIC_DRAW)
        gl.bindBuffer(gl.ARRAY_BUFFER, wpColBuf)
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(wCol), gl.DYNAMIC_DRAW)
        gl.bindBuffer(gl.ARRAY_BUFFER, slicePosBuf)
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(sPos), gl.DYNAMIC_DRAW)
        gl.bindBuffer(gl.ARRAY_BUFFER, sliceColBuf)
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(sCol), gl.DYNAMIC_DRAW)
        gl.bindBuffer(gl.ARRAY_BUFFER, tubePosBuf)
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(tPos), gl.DYNAMIC_DRAW)
        gl.bindBuffer(gl.ARRAY_BUFFER, tubeNormBuf)
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(tNorm), gl.DYNAMIC_DRAW)
        gl.bindBuffer(gl.ARRAY_BUFFER, tubeColBuf)
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(tCol), gl.DYNAMIC_DRAW)
      }

      if (actPts !== builtActual || exagChanged || radiusChanged) {
        builtActual = actPts
        const aLPos: number[] = []
        const aLCol: number[] = []
        const aSPos: number[] = []
        const aSCol: number[] = []
        const aTPos: number[] = []
        const aTNorm: number[] = []
        const aTCol: number[] = []

        const unitNormA = (p: [number, number, number], c: [number, number, number]): [number, number, number] => {
          const dx = p[0] - c[0], dy = p[1] - c[1], dz = p[2] - c[2]
          const l = Math.hypot(dx, dy, dz) || 1
          return [dx / l, dy / l, dz / l]
        }

        // Split into continuous segments respecting breakBefore
        const segs: ActualTrackPoint[][] = []
        let curSeg: ActualTrackPoint[] = []
        for (const p of actPts) {
          if (p.breakBefore && curSeg.length) {
            segs.push(curSeg)
            curSeg = []
          }
          curSeg.push(p)
        }
        if (curSeg.length) segs.push(curSeg)

        const upm = mesh.unitsPerMeter
        const SEG = 14
        const SLICE_W = 6
        const SLICE_THICK_M = 3.6
        for (const seg of segs) {
          for (let i = 0; i < seg.length - 1; i++) {
            const a = seg[i], b = seg[i + 1]
            const ga = sampleMesh(mesh, a.x, a.y)
            const gb = sampleMesh(mesh, b.x, b.y)
            const p0 = to3D(a.x, a.y, Math.max(a.flightAlt, ga + 3.1), exag)
            const p1 = to3D(b.x, b.y, Math.max(b.flightAlt, gb + 3.1), exag)
            aLPos.push(...p0, ...p1)
            aLCol.push(1.0, 0.35, 0.39, 1.0, 0.35, 0.39)
          }
          if (seg.length >= 2 && rScanM > 1) {
            const stride = Math.max(1, Math.floor(seg.length / 90))
            const ringPts: ActualTrackPoint[] = []
            for (let i = 0; i < seg.length; i += stride) ringPts.push(seg[i])
            if (ringPts[ringPts.length - 1] !== seg[seg.length - 1]) ringPts.push(seg[seg.length - 1])

            const tubeRings: [number, number, number][][] = []
            const tubeNormRings: [number, number, number][][] = []
            const sliceTopRows: [number, number, number][][] = []
            const sliceBotRows: [number, number, number][][] = []
            for (let i = 0; i < ringPts.length; i++) {
              const p = ringPts[i]
              const prev = ringPts[Math.max(0, i - 1)]
              const next = ringPts[Math.min(ringPts.length - 1, i + 1)]
              let tx = next.x - prev.x
              let ty = next.y - prev.y
              const tl = Math.hypot(tx, ty) || 1
              tx /= tl; ty /= tl
              const nx = -ty, ny = tx
              const fAlt = Math.max(p.flightAlt, p.groundAlt + 1.4)
              const c3 = to3D(p.x, p.y, fAlt, exag)
              const ring: [number, number, number][] = []
              const nRing: [number, number, number][] = []
              for (let k = 0; k < SEG; k++) {
                const ang = (k / SEG) * Math.PI * 2
                const pt3 = to3D(
                  p.x + nx * (Math.cos(ang) * rScanM * upm),
                  p.y + ny * (Math.cos(ang) * rScanM * upm),
                  fAlt + Math.sin(ang) * rScanM,
                  exag,
                )
                ring.push(pt3)
                nRing.push(unitNormA(pt3, c3))
              }
              tubeRings.push(ring)
              tubeNormRings.push(nRing)
              const agl = Math.max(0, fAlt - p.groundAlt)
              const rgM = agl < rScanM ? Math.sqrt(rScanM * rScanM - agl * agl) : 0
              const topRow: [number, number, number][] = []
              const botRow: [number, number, number][] = []
              for (let j = 0; j <= SLICE_W; j++) {
                const frac = (j / SLICE_W) * 2 - 1
                const wx = p.x + nx * (frac * rgM * upm)
                const wy = p.y + ny * (frac * rgM * upm)
                const gz = sampleMesh(mesh, wx, wy)
                topRow.push(to3D(wx, wy, gz + 1.1 + SLICE_THICK_M, exag))
                botRow.push(to3D(wx, wy, gz + 1.1, exag))
              }
              sliceTopRows.push(topRow)
              sliceBotRows.push(botRow)
            }
            for (let i = 0; i < tubeRings.length - 1; i++) {
              const r0 = tubeRings[i], r1 = tubeRings[i + 1]
              const n0 = tubeNormRings[i], n1 = tubeNormRings[i + 1]
              for (let k = 0; k < SEG; k++) {
                const kn = (k + 1) % SEG
                const a = r0[k], b = r0[kn], c = r1[k], d = r1[kn]
                const na = n0[k], nb = n0[kn], nc = n1[k], nd = n1[kn]
                aTPos.push(...a, ...c, ...b, ...b, ...c, ...d)
                aTNorm.push(...na, ...nc, ...nb, ...nb, ...nc, ...nd)
                for (let v = 0; v < 6; v++) aTCol.push(1.0, 0.35, 0.39, 0.22)
              }
            }
            for (let i = 0; i < sliceTopRows.length - 1; i++) {
              const t0 = sliceTopRows[i], t1 = sliceTopRows[i + 1]
              const b0 = sliceBotRows[i], b1 = sliceBotRows[i + 1]
              for (let j = 0; j < SLICE_W; j++) {
                aSPos.push(...t0[j], ...t1[j], ...t0[j + 1], ...t0[j + 1], ...t1[j], ...t1[j + 1])
                for (let v = 0; v < 6; v++) aSCol.push(1.0, 0.35, 0.39, 0.34)
              }
              aSPos.push(...b0[0], ...b1[0], ...t0[0], ...t0[0], ...b1[0], ...t1[0])
              aSPos.push(...t0[SLICE_W], ...t1[SLICE_W], ...b0[SLICE_W], ...b0[SLICE_W], ...t1[SLICE_W], ...b1[SLICE_W])
              for (let v = 0; v < 12; v++) aSCol.push(1.0, 0.35, 0.39, 0.34)
            }
          }
        }

        actLineVertCount = aLPos.length / 3
        actSliceVertCount = aSPos.length / 3
        actTubeVertCount = aTPos.length / 3
        gl.bindBuffer(gl.ARRAY_BUFFER, actLinePosBuf)
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(aLPos), gl.DYNAMIC_DRAW)
        gl.bindBuffer(gl.ARRAY_BUFFER, actLineColBuf)
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(aLCol), gl.DYNAMIC_DRAW)
        gl.bindBuffer(gl.ARRAY_BUFFER, actSlicePosBuf)
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(aSPos), gl.DYNAMIC_DRAW)
        gl.bindBuffer(gl.ARRAY_BUFFER, actSliceColBuf)
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(aSCol), gl.DYNAMIC_DRAW)
        gl.bindBuffer(gl.ARRAY_BUFFER, actTubePosBuf)
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(aTPos), gl.DYNAMIC_DRAW)
        gl.bindBuffer(gl.ARRAY_BUFFER, actTubeNormBuf)
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(aTNorm), gl.DYNAMIC_DRAW)
        gl.bindBuffer(gl.ARRAY_BUFFER, actTubeColBuf)
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(aTCol), gl.DYNAMIC_DRAW)
      }

      if (mks !== builtMarkers || exagChanged) {
        builtMarkers = mks
        const mPos: number[] = []
        const mCol: number[] = []
        const mSize: number[] = []
        // 与 2D 地图配色 1:1 对齐：
        // 待访问奇波 #00edff · 今日已访问奇波 #22c55e · 待访问蛋 #fbbf24 · 今日已访问蛋 #a3e635
        for (const m of mks) {
          const p3 = to3D(m.x, m.y, m.z + 2.2, exag)
          mPos.push(...p3)
          if (m.kind === 'egg') {
            if (m.covered) mCol.push(0.64, 0.90, 0.21, 0.98)
            else mCol.push(0.98, 0.75, 0.14, 0.98)
            mSize.push(m.covered ? 9.2 : 9.8)
          } else {
            if (m.covered) mCol.push(0.13, 0.77, 0.37, 0.95)
            else mCol.push(0.0, 0.93, 1.0, 0.92)
            mSize.push(m.covered ? 7.0 : 6.4)
          }
        }
        mkVertCount = mPos.length / 3
        gl.bindBuffer(gl.ARRAY_BUFFER, mkPosBuf)
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(mPos), gl.DYNAMIC_DRAW)
        gl.bindBuffer(gl.ARRAY_BUFFER, mkColBuf)
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(mCol), gl.DYNAMIC_DRAW)
        gl.bindBuffer(gl.ARRAY_BUFFER, mkSizeBuf)
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(mSize), gl.DYNAMIC_DRAW)
      }

      const replayKey = replayOn ? `1:${Math.round(replayProg * 400)}` : '0'
      if (diag !== builtDiag || replayKey !== builtReplayKey || exagChanged) {
        builtDiag = diag
        builtReplayKey = replayKey
        const dLPos: number[] = []
        const dLCol: number[] = []
        const dFPos: number[] = []
        const dFCol: number[] = []
        const dPPos: number[] = []
        const dPCol: number[] = []
        const dPSize: number[] = []

        // 回放时间窗：开启回放且未到末尾时，仅高亮当前时刻附近 [curT - 10s, curT + 1.5s] 的射线与扇区
        let curT: number | null = null
        let replayPt: ActualTrackPoint | null = null
        if (replayOn && actPts.length >= 2) {
          const clamped = Math.max(0, Math.min(1, replayProg))
          const fIdx = clamped * (actPts.length - 1)
          const i0 = Math.floor(fIdx)
          const i1 = Math.min(actPts.length - 1, i0 + 1)
          const frac = fIdx - i0
          const a = actPts[i0], b = actPts[i1]
          replayPt = {
            x: a.x + (b.x - a.x) * frac,
            y: a.y + (b.y - a.y) * frac,
            flightAlt: a.flightAlt + (b.flightAlt - a.flightAlt) * frac,
            groundAlt: a.groundAlt + (b.groundAlt - a.groundAlt) * frac,
            breakBefore: false,
            timestamp: (a.timestamp !== undefined && b.timestamp !== undefined)
              ? a.timestamp + (b.timestamp - a.timestamp) * frac
              : a.timestamp,
          }
          if (replayPt.timestamp !== undefined && clamped < 0.995) curT = replayPt.timestamp
          // 绘制 3D 玩家回放指示点 + 垂线到地面
          const rp3 = to3D(replayPt.x, replayPt.y, replayPt.flightAlt + 1.8, exag)
          const rg3 = to3D(replayPt.x, replayPt.y, replayPt.groundAlt + 0.5, exag)
          dLPos.push(...rp3, ...rg3)
          dLCol.push(1.0, 1.0, 1.0, 0.85, 1.0, 0.35, 0.39, 0.85)
          dPPos.push(...rp3)
          dPCol.push(1.0, 1.0, 1.0, 1.0)
          dPSize.push(14.0)
        }

        const inWindow = (t?: number) => {
          if (curT === null || t === undefined) return true
          // 回放模式按时间累积展示已发生的射线与扇区（不让刚飞过的射线突然消失）
          return t <= curT + 1.5
        }
        const isRecent = (t?: number) => {
          if (curT === null || t === undefined) return true
          return t >= curT - 10.0 && t <= curT + 1.5
        }

        // 1. 2D 方位交会射线 + 按距离动态收窄的方向扇区（半透明，不遮挡地形与点位）
        const FAN_SEG = 12
        for (const r of diag.rays2D) {
          if (!inWindow(r.t)) continue
          const hot = isRecent(r.t)
          const p0 = to3D(r.px, r.py, r.pz + 1.2, exag)
          const p1 = to3D(r.tx, r.ty, r.tz + 1.2, exag)
          dLPos.push(...p0, ...p1)
          const lc = r.isEgg ? [0.98, 0.85, 0.24] : [0.22, 0.92, 0.98]
          const alpha = hot ? 0.24 : 0.10
          dLCol.push(lc[0], lc[1], lc[2], alpha, lc[0], lc[1], lc[2], alpha)

          // 动态方向扇区（以世界航向 0°=东/+x, 90°=北/+y 计算，与后端 3D 匹配扇区完全一致）
          if (hot) {
            const centerRad = (r.bearingDeg * Math.PI) / 180
            const rClampM = Math.max(12, Math.min(110, r.radiusM))
            const halfDeg = Math.max(10, Math.min(16, (Math.atan2(10, rClampM) * 180) / Math.PI + 4.5))
            const halfRad = (halfDeg * Math.PI) / 180
            const distU = rClampM * mesh.unitsPerMeter
            const fc = r.isEgg ? [0.98, 0.80, 0.15, 0.06] : [0.20, 0.82, 0.98, 0.06]
            for (let s = 0; s < FAN_SEG; s++) {
              const a0 = centerRad - halfRad + (2 * halfRad * s) / FAN_SEG
              const a1 = centerRad - halfRad + (2 * halfRad * (s + 1)) / FAN_SEG
              const q0 = to3D(r.px + Math.cos(a0) * distU, r.py + Math.sin(a0) * distU, r.tz + 1.0, exag)
              const q1 = to3D(r.px + Math.cos(a1) * distU, r.py + Math.sin(a1) * distU, r.tz + 1.0, exag)
              dFPos.push(...p0, ...q0, ...q1)
              for (let v = 0; v < 3; v++) dFCol.push(fc[0], fc[1], fc[2], fc[3])
            }
            // 扇区两条边界线（极淡半透明）
            const eL = to3D(r.px + Math.cos(centerRad - halfRad) * distU, r.py + Math.sin(centerRad - halfRad) * distU, r.tz + 1.0, exag)
            const eR = to3D(r.px + Math.cos(centerRad + halfRad) * distU, r.py + Math.sin(centerRad + halfRad) * distU, r.tz + 1.0, exag)
            dLPos.push(...p0, ...eL, ...p0, ...eR)
            for (let v = 0; v < 4; v++) dLCol.push(fc[0], fc[1], fc[2], 0.13)
          }
        }

        // 2. 3D 浮标射线（从实际飞行航线直连地面目标落点，半透明，蛋3D用醒目暖橙红与黄线区分）
        for (const r of diag.rays3D) {
          if (!inWindow(r.t)) continue
          const hot = isRecent(r.t)
          const p0 = to3D(r.px, r.py, r.pz + 1.2, exag)
          const pg = to3D(r.tx, r.ty, r.tGroundZ + 0.8, exag)
          const rc = r.isEgg ? [0.98, 0.45, 0.08] : [0.98, 0.36, 0.74]
          const alpha = hot ? 0.36 : 0.15
          dLPos.push(...p0, ...pg)
          dLCol.push(rc[0], rc[1], rc[2], alpha, rc[0], rc[1], rc[2], alpha)
        }

        // 3. 确认点 / 疑似点 地面定位小锚点（立体圆标由同步 2D HUD 层渲染）
        for (const pt of diag.points) {
          if (curT !== null && pt.t !== undefined && pt.t > curT + 1.5) continue
          const pg = to3D(pt.x, pt.y, pt.groundZ + 0.8, exag)
          dPPos.push(...pg)
          if (pt.isEgg) {
            dPCol.push(0.98, 0.75, 0.14, 0.95)
            dPSize.push(9.5)
          } else if (pt.suspected) {
            dPCol.push(0.96, 0.62, 0.14, 0.9)
            dPSize.push(9.0)
          } else {
            dPCol.push(0.93, 0.28, 0.60, 0.95)
            dPSize.push(10.0)
          }
        }

        diagLineVertCount = dLPos.length / 3
        diagFanVertCount = dFPos.length / 3
        diagPtVertCount = dPPos.length / 3
        gl.bindBuffer(gl.ARRAY_BUFFER, diagLinePosBuf)
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(dLPos), gl.DYNAMIC_DRAW)
        gl.bindBuffer(gl.ARRAY_BUFFER, diagLineColBuf)
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(dLCol), gl.DYNAMIC_DRAW)
        gl.bindBuffer(gl.ARRAY_BUFFER, diagFanPosBuf)
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(dFPos), gl.DYNAMIC_DRAW)
        gl.bindBuffer(gl.ARRAY_BUFFER, diagFanColBuf)
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(dFCol), gl.DYNAMIC_DRAW)
        gl.bindBuffer(gl.ARRAY_BUFFER, diagPtPosBuf)
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(dPPos), gl.DYNAMIC_DRAW)
        gl.bindBuffer(gl.ARRAY_BUFFER, diagPtColBuf)
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(dPCol), gl.DYNAMIC_DRAW)
        gl.bindBuffer(gl.ARRAY_BUFFER, diagPtSizeBuf)
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(dPSize), gl.DYNAMIC_DRAW)
      }
    }

    let dragging: 'orbit' | 'pan' | null = null
    let lastX = 0, lastY = 0
    const onDown = (e: MouseEvent) => {
      dragging = e.button === 2 || e.shiftKey ? 'pan' : 'orbit'
      lastX = e.clientX; lastY = e.clientY
    }
    const onMove = (e: MouseEvent) => {
      if (!dragging) return
      const dx = e.clientX - lastX, dy = e.clientY - lastY
      lastX = e.clientX; lastY = e.clientY
      if (dragging === 'orbit') {
        camRef.current.yaw -= dx * 0.007
        camRef.current.pitch = Math.max(0.12, Math.min(1.48, camRef.current.pitch + dy * 0.007))
      } else {
        const s = camRef.current.dist * 0.0018
        const cy = Math.cos(camRef.current.yaw), sy = Math.sin(camRef.current.yaw)
        camRef.current.panX -= (dx * cy - dy * sy) * s
        camRef.current.panZ -= (dx * sy + dy * cy) * s
      }
    }
    const onUp = () => { dragging = null }
    const onWheel = (e: WheelEvent) => {
      e.preventDefault()
      camRef.current.dist = Math.max(0.45, Math.min(5.0, camRef.current.dist * (1 + e.deltaY * 0.001)))
    }
    const onCtx = (e: MouseEvent) => e.preventDefault()
    canvas.addEventListener('mousedown', onDown)
    window.addEventListener('mousemove', onMove)
    window.addEventListener('mouseup', onUp)
    canvas.addEventListener('wheel', onWheel, { passive: false })
    canvas.addEventListener('contextmenu', onCtx)

    let raf = 0
    let frames = 0
    let lastPerfTime = performance.now()
    let renderMsAcc = 0

    const render = () => {
      const t0 = performance.now()
      const dpr = Math.min(window.devicePixelRatio || 1, 2)
      const w = Math.max(1, Math.floor(canvas.clientWidth * dpr))
      const h = Math.max(1, Math.floor(canvas.clientHeight * dpr))
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w; canvas.height = h
      }
      gl.viewport(0, 0, w, h)
      gl.clearColor(0.06, 0.09, 0.13, 1.0)
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT)
      gl.enable(gl.DEPTH_TEST)

      const {
        samples: curSamples,
        actualTrack: curActual,
        markers: curMarkers,
        diagnostics: curDiag,
        scanRadiusM: curRadius,
        showCorridor: curCorr,
        showGroundSlice: curSlice,
        showActualTrack: curActTrack,
        showActualCoverage: curActCov,
        showReplayDiag: curShowDiag,
        replayOpen: curReplayOpen,
        replayProgress: curReplayProg,
        exaggeration: exag,
        tintBlend: tBlend,
      } = stateRef.current
      rebuildGeometry(exag, curSamples, curActual, curMarkers, curDiag, curRadius, curReplayOpen, curReplayProg)

      const cam = camRef.current
      const centerY = ((mesh.altMax - mesh.altMin) * 0.35) * altScaleBase * exag
      const target: [number, number, number] = [cam.panX, centerY, cam.panZ]
      const eye: [number, number, number] = [
        target[0] + cam.dist * Math.cos(cam.pitch) * Math.sin(cam.yaw),
        target[1] + cam.dist * Math.sin(cam.pitch),
        target[2] + cam.dist * Math.cos(cam.pitch) * Math.cos(cam.yaw),
      ]
      const proj = mat4Perspective((42 * Math.PI) / 180, w / h, 0.05, 30.0)
      const view = mat4LookAt(eye, target)
      const mvp = mat4Mul(proj, view)

      gl.useProgram(terrainProg)
      gl.uniformMatrix4fv(gl.getUniformLocation(terrainProg, 'uMvp'), false, mvp)
      gl.uniform1f(gl.getUniformLocation(terrainProg, 'uHasTex'), hasTex)
      gl.uniform1f(gl.getUniformLocation(terrainProg, 'uTintBlend'), tBlend)
      gl.activeTexture(gl.TEXTURE0)
      gl.bindTexture(gl.TEXTURE_2D, tex)
      gl.uniform1i(gl.getUniformLocation(terrainProg, 'uTex'), 0)

      const bindAttr = (prog: WebGLProgram, name: string, buf: WebGLBuffer, size: number) => {
        const loc = gl.getAttribLocation(prog, name)
        if (loc < 0) return
        gl.bindBuffer(gl.ARRAY_BUFFER, buf)
        gl.enableVertexAttribArray(loc)
        gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0)
      }
      bindAttr(terrainProg, 'aPos', posBuf, 3)
      bindAttr(terrainProg, 'aNorm', normBuf, 3)
      bindAttr(terrainProg, 'aUv', uvBuf, 2)
      bindAttr(terrainProg, 'aTint', tintBuf, 3)
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf)
      gl.drawElements(gl.TRIANGLES, indexArr.length, gl.UNSIGNED_SHORT, 0)

      // Translucent layers with hardware STENCIL-BUFFER UNION (zero corner/self-overlap double-blending!)
      const hasPlannedAlpha = (curSlice && sliceVertCount > 0) || (curCorr && tubeVertCount > 0)
      const hasActualAlpha = curActCov && ((curSlice && actSliceVertCount > 0) || (curCorr && actTubeVertCount > 0))
      if (hasPlannedAlpha || hasActualAlpha) {
        gl.enable(gl.BLEND)
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA)
        gl.depthMask(false)
        gl.enable(gl.STENCIL_TEST)
        gl.stencilMask(0xff)
        gl.useProgram(alphaProg)
        gl.uniformMatrix4fv(gl.getUniformLocation(alphaProg, 'uMvp'), false, mvp)
        if (curSlice && sliceVertCount > 0) {
          gl.clearStencil(0)
          gl.clear(gl.STENCIL_BUFFER_BIT)
          gl.stencilFunc(gl.NOTEQUAL, 1, 0xff)
          gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE)
          bindAttr(alphaProg, 'aPos', slicePosBuf, 3)
          bindAttr(alphaProg, 'aCol', sliceColBuf, 4)
          gl.drawArrays(gl.TRIANGLES, 0, sliceVertCount)
        }
        if (curActCov && curSlice && actSliceVertCount > 0) {
          gl.clearStencil(0)
          gl.clear(gl.STENCIL_BUFFER_BIT)
          gl.stencilFunc(gl.NOTEQUAL, 1, 0xff)
          gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE)
          bindAttr(alphaProg, 'aPos', actSlicePosBuf, 3)
          bindAttr(alphaProg, 'aCol', actSliceColBuf, 4)
          gl.drawArrays(gl.TRIANGLES, 0, actSliceVertCount)
        }
        if (curCorr && (tubeVertCount > 0 || (curActCov && actTubeVertCount > 0))) {
          gl.useProgram(corridorProg)
          gl.uniformMatrix4fv(gl.getUniformLocation(corridorProg, 'uMvp'), false, mvp)
          gl.uniform3f(gl.getUniformLocation(corridorProg, 'uCamPos'), eye[0], eye[1], eye[2])
          if (tubeVertCount > 0) {
            gl.clearStencil(0)
            gl.clear(gl.STENCIL_BUFFER_BIT)
            gl.stencilFunc(gl.NOTEQUAL, 1, 0xff)
            gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE)
            bindAttr(corridorProg, 'aPos', tubePosBuf, 3)
            bindAttr(corridorProg, 'aNorm', tubeNormBuf, 3)
            bindAttr(corridorProg, 'aCol', tubeColBuf, 4)
            gl.drawArrays(gl.TRIANGLES, 0, tubeVertCount)
          }
          if (curActCov && actTubeVertCount > 0) {
            gl.clearStencil(0)
            gl.clear(gl.STENCIL_BUFFER_BIT)
            gl.stencilFunc(gl.NOTEQUAL, 1, 0xff)
            gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE)
            bindAttr(corridorProg, 'aPos', actTubePosBuf, 3)
            bindAttr(corridorProg, 'aNorm', actTubeNormBuf, 3)
            bindAttr(corridorProg, 'aCol', actTubeColBuf, 4)
            gl.drawArrays(gl.TRIANGLES, 0, actTubeVertCount)
          }
        }
        gl.disable(gl.STENCIL_TEST)
        gl.depthMask(true)
        gl.disable(gl.BLEND)
      }

      // Draw planned route polyline & waypoints AFTER translucent corridor so they are always crisp
      if (lineVertCount > 0) {
        gl.useProgram(lineProg)
        gl.uniformMatrix4fv(gl.getUniformLocation(lineProg, 'uMvp'), false, mvp)
        bindAttr(lineProg, 'aPos', linePosBuf, 3)
        bindAttr(lineProg, 'aCol', lineColBuf, 3)
        gl.drawArrays(gl.LINES, 0, lineVertCount)
      }

      // Draw recent actual flight trajectory in crisp red (#ff5964)
      if (curActTrack && actLineVertCount > 0) {
        gl.useProgram(lineProg)
        gl.uniformMatrix4fv(gl.getUniformLocation(lineProg, 'uMvp'), false, mvp)
        bindAttr(lineProg, 'aPos', actLinePosBuf, 3)
        bindAttr(lineProg, 'aCol', actLineColBuf, 3)
        gl.drawArrays(gl.LINES, 0, actLineVertCount)
      }

      if (wpVertCount > 0) {
        gl.useProgram(lineProg)
        gl.uniformMatrix4fv(gl.getUniformLocation(lineProg, 'uMvp'), false, mvp)
        bindAttr(lineProg, 'aPos', wpPosBuf, 3)
        bindAttr(lineProg, 'aCol', wpColBuf, 3)
        gl.drawArrays(gl.POINTS, 0, wpVertCount)
      }

      // 3D Kibo spawn & egg markers
      if (mkVertCount > 0) {
        gl.enable(gl.BLEND)
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA)
        gl.useProgram(markerProg)
        gl.uniformMatrix4fv(gl.getUniformLocation(markerProg, 'uMvp'), false, mvp)
        bindAttr(markerProg, 'aPos', mkPosBuf, 3)
        bindAttr(markerProg, 'aCol', mkColBuf, 4)
        bindAttr(markerProg, 'aSize', mkSizeBuf, 1)
        gl.drawArrays(gl.POINTS, 0, mkVertCount)
        gl.disable(gl.BLEND)
      }

      // 飞行复现几何诊断：半透明方向扇区 + 半透明 2D/3D 射线 + 地面锚点
      if (curShowDiag || curReplayOpen) {
        if (diagFanVertCount > 0) {
          gl.enable(gl.BLEND)
          gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA)
          gl.depthMask(false)
          gl.useProgram(alphaProg)
          gl.uniformMatrix4fv(gl.getUniformLocation(alphaProg, 'uMvp'), false, mvp)
          bindAttr(alphaProg, 'aPos', diagFanPosBuf, 3)
          bindAttr(alphaProg, 'aCol', diagFanColBuf, 4)
          gl.drawArrays(gl.TRIANGLES, 0, diagFanVertCount)
          gl.depthMask(true)
          gl.disable(gl.BLEND)
        }
        if (diagLineVertCount > 0) {
          gl.enable(gl.BLEND)
          gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA)
          gl.depthMask(false)
          gl.useProgram(alphaProg)
          gl.uniformMatrix4fv(gl.getUniformLocation(alphaProg, 'uMvp'), false, mvp)
          bindAttr(alphaProg, 'aPos', diagLinePosBuf, 3)
          bindAttr(alphaProg, 'aCol', diagLineColBuf, 4)
          gl.drawArrays(gl.LINES, 0, diagLineVertCount)
          gl.depthMask(true)
          gl.disable(gl.BLEND)
        }
        if (diagPtVertCount > 0) {
          gl.enable(gl.BLEND)
          gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA)
          gl.useProgram(markerProg)
          gl.uniformMatrix4fv(gl.getUniformLocation(markerProg, 'uMvp'), false, mvp)
          bindAttr(markerProg, 'aPos', diagPtPosBuf, 3)
          bindAttr(markerProg, 'aCol', diagPtColBuf, 4)
          bindAttr(markerProg, 'aSize', diagPtSizeBuf, 1)
          gl.drawArrays(gl.POINTS, 0, diagPtVertCount)
          gl.disable(gl.BLEND)
        }
      }

      // 同步 2D HUD 层：在识别到的特殊奇波与奇波蛋（含疑似）位置立起 2D 同款圆标
      const hud = hudCanvasRef.current
      if (hud) {
        const cssW = Math.max(1, canvas.clientWidth)
        const cssH = Math.max(1, canvas.clientHeight)
        if (hud.width !== w || hud.height !== h) {
          hud.width = w
          hud.height = h
        }
        const hctx = hud.getContext('2d')
        if (hctx) {
          hctx.setTransform(dpr, 0, 0, dpr, 0, 0)
          hctx.clearRect(0, 0, cssW, cssH)

          if (curDiag.points.length > 0) {
            let curT: number | null = null
            if (curReplayOpen && curActual.length >= 2) {
              const clamped = Math.max(0, Math.min(1, curReplayProg))
              const fIdx = clamped * (curActual.length - 1)
              const i0 = Math.floor(fIdx)
              const i1 = Math.min(curActual.length - 1, i0 + 1)
              const frac = fIdx - i0
              const a = curActual[i0], b = curActual[i1]
              const ts = (a.timestamp !== undefined && b.timestamp !== undefined)
                ? a.timestamp + (b.timestamp - a.timestamp) * frac
                : a.timestamp
              if (ts !== undefined && clamped < 0.995) curT = ts
            }

            const project = (p3: [number, number, number]): [number, number, number] | null => {
              const x = p3[0], y = p3[1], z = p3[2]
              const cx = mvp[0] * x + mvp[4] * y + mvp[8] * z + mvp[12]
              const cy = mvp[1] * x + mvp[5] * y + mvp[9] * z + mvp[13]
              const cz = mvp[2] * x + mvp[6] * y + mvp[10] * z + mvp[14]
              const cw = mvp[3] * x + mvp[7] * y + mvp[11] * z + mvp[15]
              if (cw <= 0.01) return null
              const ndcX = cx / cw
              const ndcY = cy / cw
              const ndcZ = cz / cw
              if (ndcZ < -1 || ndcZ > 1) return null
              return [(ndcX * 0.5 + 0.5) * cssW, (0.5 - ndcY * 0.5) * cssH, ndcZ]
            }

            // 按深度从远到近绘制，避免近处圆标被远处遮挡
            const projected: {
              pt: DiagPoint
              base: [number, number, number]
              top: [number, number, number]
            }[] = []
            for (const pt of curDiag.points) {
              if (curT !== null && pt.t !== undefined && pt.t > curT + 1.5) continue
              const base = project(to3D(pt.x, pt.y, pt.groundZ + 0.6, exag))
              const top = project(to3D(pt.x, pt.y, pt.groundZ + 14.0, exag))
              if (!base || !top) continue
              if (top[0] < -32 || top[0] > cssW + 32 || top[1] < -32 || top[1] > cssH + 32) continue
              projected.push({ pt, base, top })
            }
            projected.sort((a, b) => b.top[2] - a.top[2])

            for (const { pt, base, top } of projected) {
              const isSus = pt.suspected
              const isEgg = pt.isEgg
              const ringColor = isSus ? '#f59e0b' : isEgg ? '#eab308' : '#ec4899'
              const radius = isSus ? 12.5 : 14.5

              hctx.save()
              hctx.globalAlpha = isSus ? 0.88 : 1.0

              // 立柱细线
              hctx.beginPath()
              hctx.moveTo(base[0], base[1])
              hctx.lineTo(top[0], top[1] + radius)
              hctx.strokeStyle = ringColor
              hctx.lineWidth = 1.6
              if (isSus) hctx.setLineDash([3, 2.5])
              hctx.stroke()
              hctx.setLineDash([])

              // 圆形底盘 + 外光晕
              hctx.beginPath()
              hctx.arc(top[0], top[1], radius, 0, Math.PI * 2)
              hctx.fillStyle = 'rgba(15, 23, 34, 0.90)'
              hctx.shadowColor = ringColor
              hctx.shadowBlur = isSus ? 5 : 9
              hctx.fill()
              hctx.shadowBlur = 0

              // 圆标内图标（复用 2D 同款 special.webp / egg.webp）
              const iconImg = isEgg ? badgeIconsRef.current.egg : badgeIconsRef.current.special
              if (iconImg && iconImg.complete && iconImg.naturalWidth > 0) {
                hctx.save()
                hctx.beginPath()
                hctx.arc(top[0], top[1], radius - 2, 0, Math.PI * 2)
                hctx.clip()
                const s = (radius - 2.5) * 2
                hctx.drawImage(iconImg, top[0] - s / 2, top[1] - s / 2, s, s)
                hctx.restore()
              } else {
                hctx.fillStyle = ringColor
                hctx.font = 'bold 12px sans-serif'
                hctx.textAlign = 'center'
                hctx.textBaseline = 'middle'
                hctx.fillText(isEgg ? '◇' : isSus ? '?' : '!', top[0], top[1])
              }

              // 外框圆环（确认=实线，疑似=虚线）
              hctx.beginPath()
              hctx.arc(top[0], top[1], radius, 0, Math.PI * 2)
              hctx.strokeStyle = ringColor
              hctx.lineWidth = isSus ? 2.0 : 2.3
              if (isSus) hctx.setLineDash([4, 3])
              hctx.stroke()
              hctx.setLineDash([])

              // 疑似角标 “?”
              if (isSus) {
                const bx = top[0] + radius * 0.72
                const by = top[1] - radius * 0.72
                hctx.beginPath()
                hctx.arc(bx, by, 5.5, 0, Math.PI * 2)
                hctx.fillStyle = '#f59e0b'
                hctx.fill()
                hctx.strokeStyle = '#0f1722'
                hctx.lineWidth = 1.2
                hctx.stroke()
                hctx.fillStyle = '#0f1722'
                hctx.font = 'bold 8.5px sans-serif'
                hctx.textAlign = 'center'
                hctx.textBaseline = 'middle'
                hctx.fillText('?', bx, by + 0.3)
              }

              hctx.restore()
            }
          }
        }
      }

      renderMsAcc += performance.now() - t0
      frames++
      const now = performance.now()
      if (now - lastPerfTime >= 600) {
        const fps = Math.round((frames * 1000) / (now - lastPerfTime))
        const avgMs = Math.round((renderMsAcc / frames) * 100) / 100
        onPerf(fps, avgMs)
        frames = 0
        renderMsAcc = 0
        lastPerfTime = now
      }
      raf = requestAnimationFrame(render)
    }
    raf = requestAnimationFrame(render)

    return () => {
      cancelAnimationFrame(raf)
      canvas.removeEventListener('mousedown', onDown)
      window.removeEventListener('mousemove', onMove)
      window.removeEventListener('mouseup', onUp)
      canvas.removeEventListener('wheel', onWheel)
      canvas.removeEventListener('contextmenu', onCtx)
    }
  }, [mesh, textureImg, onPerf])

  const replayCurPt = useMemo(() => {
    if (!replayOpen || actualTrack.length < 2) return null
    const clamped = Math.max(0, Math.min(1, replayProgress))
    const idx = Math.min(actualTrack.length - 1, Math.round(clamped * (actualTrack.length - 1)))
    return actualTrack[idx]
  }, [replayOpen, actualTrack, replayProgress])

  const replayDurationS = useMemo(() => {
    if (actualTrack.length < 2) return 0
    const t0 = actualTrack[0].timestamp
    const t1 = actualTrack[actualTrack.length - 1].timestamp
    return (t0 !== undefined && t1 !== undefined && t1 > t0) ? (t1 - t0) : actualTrack.length * 0.5
  }, [actualTrack])

  const fmtTime = (sec: number) => {
    const s = Math.max(0, Math.round(sec))
    return `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`
  }

  return (
    <div className="relative flex h-full w-full flex-col overflow-hidden rounded-xl border bg-[#0f1722]">
      <canvas ref={canvasRef} className="h-full w-full cursor-grab active:cursor-grabbing" />
      <canvas ref={hudCanvasRef} className="pointer-events-none absolute inset-0 h-full w-full" />

      {/* 左上精简操作提示 */}
      <div className="pointer-events-none absolute top-3 left-3 rounded-lg border border-white/10 bg-black/55 px-2.5 py-1.5 text-[11px] text-slate-200 backdrop-blur-md">
        <div className="flex items-center gap-2 text-[10px] text-slate-300">
          <span>左键旋转</span>
          <span className="opacity-40">·</span>
          <span>滚轮缩放</span>
          <span className="opacity-40">·</span>
          <span>右键 / Shift 平移</span>
        </div>
      </div>

      {/* 右上浮动毛玻璃控制区 */}
      {overlayControls}

      {/* 左下 2D/3D 一致图例胶囊 */}
      <div
        className={`pointer-events-none absolute left-3 flex flex-wrap items-center gap-x-3 gap-y-1 rounded-lg border border-white/10 bg-black/60 px-2.5 py-1.5 text-[10px] text-slate-200 backdrop-blur-md ${
          replayOpen && actualTrack.length >= 2 ? 'bottom-16' : 'bottom-3'
        }`}
      >
        <span className="inline-flex items-center gap-1.5"><i className="inline-block size-2 rounded-full bg-[#00edff]" />待访问奇波</span>
        <span className="inline-flex items-center gap-1.5"><i className="inline-block size-2 rounded-full bg-[#22c55e]" />今日已访问奇波</span>
        <span className="inline-flex items-center gap-1.5"><i className="inline-block size-2 rounded-full bg-[#fbbf24]" />待访问蛋</span>
        <span className="inline-flex items-center gap-1.5"><i className="inline-block size-2 rounded-full bg-[#a3e635]" />今日已访问蛋</span>
        {(showReplayDiag || replayOpen) && (
          <>
            <span className="inline-flex items-center gap-1.5"><i className="inline-block h-0.5 w-3 bg-cyan-300/80" />奇波2D射线</span>
            <span className="inline-flex items-center gap-1.5"><i className="inline-block h-0.5 w-3 bg-pink-400/85" />奇波3D射线</span>
            <span className="inline-flex items-center gap-1.5"><i className="inline-block h-0.5 w-3 bg-yellow-300/85" />蛋2D射线</span>
            <span className="inline-flex items-center gap-1.5"><i className="inline-block h-0.5 w-3 bg-orange-500/90" />蛋3D射线</span>
          </>
        )}
      </div>

      {replayOpen && actualTrack.length >= 2 && (
        <div className="absolute right-3 bottom-3 left-3 flex items-center gap-2.5 rounded-xl border border-white/15 bg-black/75 px-3 py-2 text-xs text-slate-100 backdrop-blur-md">
          <Button
            size="sm"
            variant="ghost"
            className="h-7 w-7 shrink-0 rounded-full p-0 text-white hover:bg-white/15"
            onClick={onToggleReplayPlay}
            aria-label={replayPlaying ? '暂停回放' : '播放回放'}
          >
            {replayPlaying ? <Pause className="size-3.5" /> : <Play className="size-3.5" />}
          </Button>
          <select
            className="h-7 shrink-0 rounded-md border border-white/20 bg-black/50 px-1.5 font-mono text-[11px] text-slate-100"
            value={replaySpeed}
            onChange={(e) => onChangeReplaySpeed(Number(e.target.value))}
            title="回放倍速"
          >
            <option value={1}>1×</option>
            <option value={2}>2×</option>
            <option value={4}>4×</option>
            <option value={8}>8×</option>
          </select>
          <input
            type="range"
            min={0}
            max={1}
            step={0.002}
            value={replayProgress}
            onChange={(e) => onChangeReplayProgress(Number(e.target.value))}
            className="h-1.5 min-w-0 flex-1 accent-cyan-400"
            aria-label="3D 飞行回放进度"
          />
          <span className="shrink-0 font-mono text-[11px] text-slate-300 tabular-nums">
            {fmtTime(replayProgress * replayDurationS)} / {fmtTime(replayDurationS)}
          </span>
          {replayCurPt && (
            <span className="hidden shrink-0 font-mono text-[11px] text-cyan-300 tabular-nums md:inline">
              ({replayCurPt.x.toFixed(0)}, {replayCurPt.y.toFixed(0)}) · Z {replayCurPt.flightAlt.toFixed(1)}
            </span>
          )}
        </div>
      )}
    </div>
  )
}

function Terrain2DProfileView({
  mesh,
  textureImg,
  samples,
  totalDistM,
  tintBlend,
}: {
  mesh: MeshData
  textureImg: HTMLImageElement | null
  samples: RouteProfilePoint[]
  totalDistM: number
  tintBlend: number
}) {
  const mapCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const profCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const [hoverInfo, setHoverInfo] = useState<{ x: number; y: number; alt: number } | null>(null)

  useEffect(() => {
    const canvas = mapCanvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    const W = Math.max(100, canvas.clientWidth)
    const H = Math.max(100, canvas.clientHeight)
    canvas.width = Math.floor(W * dpr)
    canvas.height = Math.floor(H * dpr)
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)

    ctx.fillStyle = '#0f1722'
    ctx.fillRect(0, 0, W, H)

    const [xMin, yMin, xMax, yMax] = mesh.bounds
    const aspect = (xMax - xMin) / Math.max(1e-6, yMax - yMin)
    let drawW = W - 20
    let drawH = drawW / aspect
    if (drawH > H - 20) {
      drawH = H - 20
      drawW = drawH * aspect
    }
    const ox = (W - drawW) / 2
    const oy = (H - drawH) / 2

    if (textureImg) {
      ctx.drawImage(textureImg, ox, oy, drawW, drawH)
    }

    const off = document.createElement('canvas')
    off.width = mesh.cols
    off.height = mesh.rows
    const octx = off.getContext('2d')!
    const imgData = octx.createImageData(mesh.cols, mesh.rows)
    const span = Math.max(1, mesh.altMax - mesh.altMin)
    for (let r = 0; r < mesh.rows; r++) {
      for (let c = 0; c < mesh.cols; c++) {
        const [cr, cg, cb] = elevationRgb((mesh.grid[r][c] - mesh.altMin) / span)
        const idx = (r * mesh.cols + c) * 4
        imgData.data[idx] = cr
        imgData.data[idx + 1] = cg
        imgData.data[idx + 2] = cb
        imgData.data[idx + 3] = Math.round((textureImg ? tintBlend : 0.92) * 255)
      }
    }
    octx.putImageData(imgData, 0, 0)
    ctx.drawImage(off, ox, oy, drawW, drawH)

    const toPx = (wx: number, wy: number): [number, number] => [
      ox + ((wx - xMin) / Math.max(1e-6, xMax - xMin)) * drawW,
      oy + ((yMax - wy) / Math.max(1e-6, yMax - yMin)) * drawH,
    ]

    if (samples.length > 1) {
      ctx.lineWidth = 2.5
      for (let i = 0; i < samples.length - 1; i++) {
        const a = samples[i], b = samples[i + 1]
        const [ax, ay] = toPx(a.x, a.y)
        const [bx, by] = toPx(b.x, b.y)
        const danger = a.flightAlt < a.groundAlt + 6 || b.flightAlt < b.groundAlt + 6
        ctx.strokeStyle = danger ? '#ef4444' : '#38bdf8'
        ctx.beginPath()
        ctx.moveTo(ax, ay)
        ctx.lineTo(bx, by)
        ctx.stroke()
      }
      for (const pt of samples) {
        if (pt.wpIndex === null) continue
        const [px, py] = toPx(pt.x, pt.y)
        ctx.fillStyle = pt.wpIndex === 0 ? '#10b981' : '#f59e0b'
        ctx.beginPath()
        ctx.arc(px, py, pt.wpIndex === 0 ? 5 : 3.5, 0, Math.PI * 2)
        ctx.fill()
      }
    }
  }, [mesh, textureImg, samples, tintBlend])

  useEffect(() => {
    const canvas = profCanvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    const W = Math.max(100, canvas.clientWidth)
    const H = Math.max(80, canvas.clientHeight)
    canvas.width = Math.floor(W * dpr)
    canvas.height = Math.floor(H * dpr)
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)

    ctx.fillStyle = '#111827'
    ctx.fillRect(0, 0, W, H)

    if (samples.length < 2) {
      ctx.fillStyle = '#94a3b8'
      ctx.font = '12px sans-serif'
      ctx.fillText('选择一条航线以查看 2D 高程剖面对比', 16, H / 2)
      return
    }

    const padL = 42, padR = 16, padT = 16, padB = 22
    const plotW = Math.max(10, W - padL - padR)
    const plotH = Math.max(10, H - padT - padB)
    let minY = Infinity, maxY = -Infinity
    for (const s of samples) {
      minY = Math.min(minY, s.groundAlt, s.flightAlt)
      maxY = Math.max(maxY, s.groundAlt, s.flightAlt)
    }
    minY = Math.floor(minY / 20) * 20 - 10
    maxY = Math.ceil(maxY / 20) * 20 + 15
    const toX = (d: number) => padL + (d / Math.max(1, totalDistM)) * plotW
    const toY = (alt: number) => padT + (1 - (alt - minY) / Math.max(1, maxY - minY)) * plotH

    ctx.strokeStyle = 'rgba(148,163,184,0.16)'
    ctx.fillStyle = '#94a3b8'
    ctx.font = '10px monospace'
    const step = maxY - minY > 180 ? 60 : 40
    for (let v = Math.ceil(minY / step) * step; v <= maxY; v += step) {
      const py = toY(v)
      ctx.beginPath()
      ctx.moveTo(padL, py)
      ctx.lineTo(W - padR, py)
      ctx.stroke()
      ctx.fillText(`${v}m`, 4, py + 3)
    }

    ctx.beginPath()
    ctx.moveTo(toX(samples[0].distM), padT + plotH)
    for (const s of samples) ctx.lineTo(toX(s.distM), toY(s.groundAlt))
    ctx.lineTo(toX(samples[samples.length - 1].distM), padT + plotH)
    ctx.closePath()
    ctx.fillStyle = 'rgba(245, 158, 11, 0.28)'
    ctx.fill()

    ctx.strokeStyle = '#f59e0b'
    ctx.lineWidth = 1.5
    ctx.beginPath()
    samples.forEach((s, idx) => {
      if (idx === 0) ctx.moveTo(toX(s.distM), toY(s.groundAlt))
      else ctx.lineTo(toX(s.distM), toY(s.groundAlt))
    })
    ctx.stroke()

    ctx.lineWidth = 2
    for (let i = 0; i < samples.length - 1; i++) {
      const a = samples[i], b = samples[i + 1]
      const danger = a.flightAlt < a.groundAlt + 6 || b.flightAlt < b.groundAlt + 6
      ctx.strokeStyle = danger ? '#ef4444' : '#38bdf8'
      ctx.beginPath()
      ctx.moveTo(toX(a.distM), toY(a.flightAlt))
      ctx.lineTo(toX(b.distM), toY(b.flightAlt))
      ctx.stroke()
    }
  }, [samples, totalDistM])

  const onMapMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = mapCanvasRef.current
    if (!canvas) return
    const rect = canvas.getBoundingClientRect()
    const mx = e.clientX - rect.left
    const my = e.clientY - rect.top
    const [xMin, yMin, xMax, yMax] = mesh.bounds
    const aspect = (xMax - xMin) / Math.max(1e-6, yMax - yMin)
    let drawW = rect.width - 20
    let drawH = drawW / aspect
    if (drawH > rect.height - 20) {
      drawH = rect.height - 20
      drawW = drawH * aspect
    }
    const ox = (rect.width - drawW) / 2
    const oy = (rect.height - drawH) / 2
    const u = (mx - ox) / drawW
    const v = (my - oy) / drawH
    if (u < 0 || u > 1 || v < 0 || v > 1) {
      setHoverInfo(null)
      return
    }
    const wx = xMin + u * (xMax - xMin)
    const wy = yMax - v * (yMax - yMin)
    setHoverInfo({ x: wx, y: wy, alt: sampleMesh(mesh, wx, wy) })
  }

  return (
    <div className="flex h-full w-full flex-col gap-2 overflow-hidden">
      <div className="relative min-h-0 flex-1 overflow-hidden rounded-xl border bg-[#0f1722]">
        <canvas
          ref={mapCanvasRef}
          onMouseMove={onMapMove}
          onMouseLeave={() => setHoverInfo(null)}
          className="h-full w-full cursor-crosshair"
        />
        <div className="pointer-events-none absolute top-2.5 left-2.5 rounded-lg bg-black/65 px-2.5 py-1.5 text-[11px] text-slate-100 backdrop-blur-sm">
          <div className="font-semibold">2D 高程热力图</div>
          <div className="mt-0.5 text-slate-300">
            {hoverInfo
              ? `坐标 (${hoverInfo.x.toFixed(0)}, ${hoverInfo.y.toFixed(0)}) · 地面高度 ${hoverInfo.alt.toFixed(1)}m`
              : '移动鼠标查看任意位置地面高度'}
          </div>
        </div>
      </div>
      <div className="h-[155px] shrink-0 overflow-hidden rounded-xl border bg-[#111827]">
        <canvas ref={profCanvasRef} className="h-full w-full" />
      </div>
    </div>
  )
}

export function Terrain3DPage() {
  const mapId = useUi((s) => s.mapId)
  const setMapId = useUi((s) => s.setMapId)
  const editingRoute = useRouteDraft((s) => s.route)
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null)
  const [panelOpen, setPanelOpen] = useState(false)
  const mapsQuery = useMaps()
  const geometryQuery = useGeometry(mapId)
  const routesQuery = useRoutes(mapId)
  const reportsQuery = useReports(mapId)
  const viewerQuery = useViewer(mapId, selectedRunId)
  const sightingsQuery = useSightings(mapId)
  const eggsQuery = useEggs(mapId)
  const officialPointsQuery = useOfficialPoints(mapId, true)
  const quickScanItem = useConfigItem('快速扫描刷新')
  const quickScanOn = quickScanItem?.value === true
  const patrolRoutesItem = useConfigItem('巡航航线')
  const patrolSelectedIds = useMemo<string[]>(() => {
    const raw = patrolRoutesItem?.value
    if (Array.isArray(raw)) return raw.filter((v): v is string => typeof v === 'string' && v.length > 0)
    if (typeof raw === 'string' && raw.trim()) return [raw.trim()]
    return []
  }, [patrolRoutesItem?.value])

  const historyRuns = useMemo(() => {
    const runs = reportsQuery.data?.runs ?? []
    return [...runs].sort((a, b) => (b.modified || 0) - (a.modified || 0))
  }, [reportsQuery.data])

  // 切换地图时重置选中的历史记录
  useEffect(() => {
    setSelectedRunId(null)
  }, [mapId])

  const routes: Route[] = useMemo(() => {
    const all = routesQuery.data?.route_store?.routes ?? []
    if (quickScanOn) {
      const filtered = all.filter((r) => !/^10[01]0\d\d$/.test(r.id))
      if (filtered.length > 0) return filtered
    }
    return all
  }, [routesQuery.data, quickScanOn])
  const activeRouteId = routesQuery.data?.route_store?.active_route_id ?? null

  // 上一次巡航页执行的任务所对应的航线 ID
  const lastExecutedRouteId = useMemo<string | null>(() => {
    const v = viewerQuery.data
    if (!v) return null
    const fromCompleted = v.routes_completed?.find((r) => r.route_id)?.route_id
    if (fromCompleted) return fromCompleted
    const fromPlanned = v.planned_routes?.find((r) => r.route_id)?.route_id
    if (fromPlanned) return fromPlanned
    const fromTraj = v.trajectory?.find((p) => p.route_id)?.route_id
    if (fromTraj) return fromTraj
    return null
  }, [viewerQuery.data])

  const [selectedRouteId, setSelectedRouteId] = useState<string>('')
  const [userPickedRoute, setUserPickedRoute] = useState(false)
  const [scope, setScope] = useState<ScopeMode>('route')
  const [altMode, setAltMode] = useState<AltMode>('route')
  const [climbM, setClimbM] = useState(35)
  const [mode, setMode] = useState<ViewMode>('3d')
  const [exaggeration, setExaggeration] = useState(1.0)
  const [tintBlend, setTintBlend] = useState(0)
  const [scanRadiusM, setScanRadiusM] = useState<number>(quickScanOn ? 100 : 50)
  const [showCorridor, setShowCorridor] = useState(true)
  const [showGroundSlice, setShowGroundSlice] = useState(true)
  const [showActualTrack, setShowActualTrack] = useState(true)
  const [showActualCoverage, setShowActualCoverage] = useState(true)
  const [showReplayDiag, setShowReplayDiag] = useState(true)
  const [replayOpen, setReplayOpen] = useState(false)
  const [replayPlaying, setReplayPlaying] = useState(false)
  const [replaySpeed, setReplaySpeed] = useState(2)
  const [replayProgress, setReplayProgress] = useState(0)
  const [showSpawns, setShowSpawns] = useState(true)
  const [showEggs, setShowEggs] = useState(true)
  const [resetTick, setResetTick] = useState(0)
  const [perf, setPerf] = useState({ fps: 0, ms: 0 })
  const [textureImg, setTextureImg] = useState<HTMLImageElement | null>(null)

  useEffect(() => {
    setScanRadiusM(quickScanOn ? 100 : 50)
  }, [quickScanOn])

  // 切换地图时重置手动选择标记，重新按默认优先级选中
  useEffect(() => {
    setUserPickedRoute(false)
  }, [mapId])

  const onPerf = useCallback((fps: number, ms: number) => setPerf({ fps, ms }), [])

  useEffect(() => {
    if (!routes.length) {
      setSelectedRouteId('')
      return
    }
    if (userPickedRoute && (selectedRouteId === '__none__' || routes.some((r) => r.id === selectedRouteId))) {
      return
    }
    // 默认优先级：1) 线路页正在编辑的线路  2) 上一次巡航页执行的任务线路  3) 巡航勾选/当前激活/首条
    const editingPick = editingRoute && routes.some((r) => r.id === editingRoute.id) ? editingRoute.id : null
    const lastRunPick = lastExecutedRouteId && routes.some((r) => r.id === lastExecutedRouteId) ? lastExecutedRouteId : null
    const patrolPick = patrolSelectedIds.find((rid) => routes.some((r) => r.id === rid)) ?? null
    const activePick = activeRouteId && routes.some((r) => r.id === activeRouteId) ? activeRouteId : null
    const preferred = editingPick ?? lastRunPick ?? patrolPick ?? activePick ?? routes[0].id
    if (preferred !== selectedRouteId) {
      setSelectedRouteId(preferred)
    }
  }, [mapId, routes, editingRoute, lastExecutedRouteId, patrolSelectedIds, activeRouteId, selectedRouteId, userPickedRoute])

  const selectedRoute: Route | null = useMemo(() => {
    if (!selectedRouteId || selectedRouteId === '__none__') return null
    if (editingRoute && editingRoute.id === selectedRouteId) return editingRoute
    return routes.find((r) => r.id === selectedRouteId) ?? null
  }, [routes, selectedRouteId, editingRoute])

  const geo = geometryQuery.data
  const effectiveField: ElevationField | null = useMemo(() => {
    if (!geo) return null
    const terrain = geo.terrain ?? geo.elevation?.terrain ?? null
    if (geo.elevation) {
      return terrain && !geo.elevation.terrain ? { ...geo.elevation, terrain } : geo.elevation
    }
    if (!terrain) return null
    const [W, H] = geo.world_size
    return {
      schema: 1,
      map_id: geo.id,
      units_per_meter: geo.units_per_meter || 3.2768,
      climb_speed_mps: 200 / 26,
      descent_speed_mps: 200 / 26,
      sample_count: terrain.w * terrain.h,
      bounds: [-W / 2, -H / 2, W / 2, H / 2],
      cols: 2,
      rows: 2,
      alt_min: terrain.min,
      alt_max: terrain.min + 255 * terrain.step,
      grid: [[terrain.min, terrain.min], [terrain.min, terrain.min]],
      terrain,
    }
  }, [geo])

  const mesh: MeshData | null = useMemo(() => {
    if (!geo || !effectiveField) return null
    const useFused = Boolean(effectiveField.fused) || (effectiveField.cols >= 200 && effectiveField.rows >= 200)
    const decoded = !useFused ? decodeTerrainHeightmap(effectiveField.terrain) : null
    const [W, H] = geo.world_size
    const upm = geo.units_per_meter || effectiveField.units_per_meter || 3.2768

    let xMin: number, yMin: number, xMax: number, yMax: number
    if (useFused) {
      ;[xMin, yMin, xMax, yMax] = effectiveField.bounds
      xMin = Math.max(-W / 2, xMin)
      xMax = Math.min(W / 2, xMax)
      yMin = Math.max(-H / 2, yMin)
      yMax = Math.min(H / 2, yMax)
    } else if (decoded) {
      const sc = decoded.scale || 1
      const txMin = (decoded.x0 - decoded.ox) * sc
      const txMax = (decoded.x0 + (decoded.w - 1) * decoded.cell - decoded.ox) * sc
      const tyMin = (decoded.z0 - decoded.oz) * sc
      const tyMax = (decoded.z0 + (decoded.h - 1) * decoded.cell - decoded.oz) * sc
      xMin = Math.max(-W / 2, Math.min(txMin, txMax))
      xMax = Math.min(W / 2, Math.max(txMin, txMax))
      yMin = Math.max(-H / 2, Math.min(tyMin, tyMax))
      yMax = Math.min(H / 2, Math.max(tyMin, tyMax))
    } else {
      ;[xMin, yMin, xMax, yMax] = effectiveField.bounds
    }

    if (selectedRoute && selectedRoute.waypoints.length >= 2 && scope === 'route') {
      let rx0 = Infinity, rx1 = -Infinity, ry0 = Infinity, ry1 = -Infinity
      for (const wp of selectedRoute.waypoints) {
        rx0 = Math.min(rx0, wp.x); rx1 = Math.max(rx1, wp.x)
        ry0 = Math.min(ry0, wp.y); ry1 = Math.max(ry1, wp.y)
      }
      const pad = Math.max(380, Math.max(rx1 - rx0, ry1 - ry0) * 0.25)
      xMin = Math.max(-W / 2, rx0 - pad)
      xMax = Math.min(W / 2, rx1 + pad)
      yMin = Math.max(-H / 2, ry0 - pad)
      yMax = Math.min(H / 2, ry1 + pad)
    }

    const cols = scope === 'full' || !selectedRoute ? 180 : 140
    const rows = Math.max(70, Math.min(180, Math.round(cols * ((yMax - yMin) / Math.max(1, xMax - xMin)))))
    const grid: number[][] = []
    let altMin = Infinity
    let altMax = -Infinity
    for (let r = 0; r < rows; r++) {
      const wy = yMax - ((yMax - yMin) * r) / (rows - 1)
      const row: number[] = []
      for (let c = 0; c < cols; c++) {
        const wx = xMin + ((xMax - xMin) * c) / (cols - 1)
        const v = (decoded ? sampleTerrainHeightmap(decoded, wx, wy) : sampleElevation(effectiveField, wx, wy)) ?? effectiveField.alt_min
        if (v < altMin) altMin = v
        if (v > altMax) altMax = v
        row.push(v)
      }
      grid.push(row)
    }
    return {
      bounds: [xMin, yMin, xMax, yMax],
      cols,
      rows,
      altMin,
      altMax,
      grid,
      unitsPerMeter: upm,
      sourceLabel: useFused
        ? `融合高精度 3D 地形 (${effectiveField.cols}×${effectiveField.rows} · ${effectiveField.sample_count} 实测点)`
        : decoded
          ? `素素 3D 地形 (${decoded.w}×${decoded.h})`
          : `旧粗网格 (${effectiveField.cols}×${effectiveField.rows})`,
    }
  }, [geo, effectiveField, selectedRoute, scope])

  useEffect(() => {
    if (!geo || !mesh || geo.image_available === false) {
      setTextureImg(null)
      return
    }
    const [W, H] = geo.world_size
    const [xMin, yMin, xMax, yMax] = mesh.bounds
    const region = [
      Math.max(0, Math.min(1, (xMin + W / 2) / W)),
      Math.max(0, Math.min(1, (H / 2 - yMax) / H)),
      Math.max(0, Math.min(1, (xMax + W / 2) / W)),
      Math.max(0, Math.min(1, (H / 2 - yMin) / H)),
    ]
    let alive = true
    const img = new Image()
    img.crossOrigin = 'anonymous'
    img.onload = () => { if (alive) setTextureImg(img) }
    img.onerror = () => { if (alive) setTextureImg(null) }
    img.src = api.imageRegionUrl(geo.id, 1536, region, geo.revision)
    return () => { alive = false }
  }, [geo, mesh])

  const routeProfile = useMemo(() => {
    if (!selectedRoute || !effectiveField) return null
    const base = buildRouteElevationProfile(selectedRoute, effectiveField)
    if (!base) return null
    if (altMode === 'route') return base
    const tpAlt = base.samples[0]?.groundAlt ?? effectiveField.alt_min
    const flatAlt = tpAlt + climbM
    let danger = 0
    const samples = base.samples.map((s) => {
      if (flatAlt < s.groundAlt + 6) danger++
      return { ...s, flightAlt: flatAlt }
    })
    return {
      ...base,
      samples,
      maxFlightAlt: flatAlt,
      dangerRatio: samples.length ? danger / samples.length : 0,
    }
  }, [selectedRoute, effectiveField, altMode, climbM])

  const dangerPct = routeProfile ? Math.round(routeProfile.dangerRatio * 100) : 0
  const samples = routeProfile?.samples ?? []
  const totalDistM = routeProfile?.totalDistM ?? 0

  // 最近一次巡航的实际飞行轨迹（优先匹配当前选中路线；若该轨迹未标 route_id 或仅看全图则全部展示）
  const actualTrack: ActualTrackPoint[] = useMemo(() => {
    if (!mesh) return []
    const raw: TrajectoryPoint[] = viewerQuery.data?.trajectory ?? []
    if (!raw.length) return []
    const hasRouteMatch = Boolean(
      selectedRoute && raw.some((p) => p.route_id && p.route_id === selectedRoute.id),
    )
    const filtered = hasRouteMatch && selectedRoute
      ? raw.filter((p) => p.route_id === selectedRoute.id)
      : raw
    if (filtered.length < 2) return []

    const [xMin, yMin, xMax, yMax] = mesh.bounds
    const out: ActualTrackPoint[] = []
    let prevSeg: string | number | undefined = undefined
    const defaultAgl = altMode === 'flat' ? climbM : 35
    for (const p of filtered) {
      if (!Number.isFinite(p.x) || !Number.isFinite(p.y)) continue
      if (p.x < xMin || p.x > xMax || p.y < yMin || p.y > yMax) {
        prevSeg = undefined
        continue
      }
      const gAlt = sampleMesh(mesh, p.x, p.y)
      // 参考规划航线上最近采样点的巡航高度（若在 120m 水平范围内），否则用默认巡航高差
      let fAlt = gAlt + defaultAgl
      if (samples.length) {
        let bestD2 = Infinity
        let bestAlt = fAlt
        const step = Math.max(1, Math.floor(samples.length / 160))
        for (let i = 0; i < samples.length; i += step) {
          const s = samples[i]
          const d2 = (s.x - p.x) * (s.x - p.x) + (s.y - p.y) * (s.y - p.y)
          if (d2 < bestD2) {
            bestD2 = d2
            bestAlt = s.flightAlt
          }
        }
        const maxDistU = 120 * mesh.unitsPerMeter
        if (bestD2 <= maxDistU * maxDistU) {
          fAlt = Math.max(bestAlt, gAlt + 3.0)
        }
      }
      const brk = Boolean(p.break_before) || (prevSeg !== undefined && p.segment_id !== prevSeg)
      prevSeg = p.segment_id
      const rawTs = (p as TrajectoryPoint & { timestamp?: number; t?: number }).timestamp ?? (p as TrajectoryPoint & { t?: number }).t
      out.push({
        x: p.x,
        y: p.y,
        flightAlt: fAlt,
        groundAlt: gAlt,
        breakBefore: brk,
        timestamp: typeof rawTs === 'number' && Number.isFinite(rawTs) ? rawTs : undefined,
        runId: typeof p.run_id === 'string' ? p.run_id : undefined,
      })
    }
    return out
  }, [mesh, viewerQuery.data, selectedRoute, samples, altMode, climbM])

  // 3D 回放动画定时器
  useEffect(() => {
    if (!replayOpen || !replayPlaying || actualTrack.length < 2) return
    const t0 = actualTrack[0].timestamp
    const t1 = actualTrack[actualTrack.length - 1].timestamp
    const durationS = Math.max(8, (t0 !== undefined && t1 !== undefined && t1 > t0) ? (t1 - t0) : actualTrack.length * 0.5)
    let rafId = 0
    let lastTs = performance.now()
    const step = (now: number) => {
      const dt = Math.min(0.1, (now - lastTs) / 1000)
      lastTs = now
      setReplayProgress((prev) => {
        const next = prev + (dt * replaySpeed) / durationS
        if (next >= 1) {
          setReplayPlaying(false)
          return 1
        }
        return next
      })
      rafId = requestAnimationFrame(step)
    }
    rafId = requestAnimationFrame(step)
    return () => cancelAnimationFrame(rafId)
  }, [replayOpen, replayPlaying, replaySpeed, actualTrack])

  // 飞行复现几何诊断数据：2D 交会射线、±18° 方向扇区、3D 浮标射线与确认/疑似点
  const diagnostics: ReplayDiagnostics = useMemo(() => {
    const empty: ReplayDiagnostics = { rays2D: [], rays3D: [], points: [] }
    if (!mesh) return empty
    const [xMin, yMin, xMax, yMax] = mesh.bounds
    const upm = mesh.unitsPerMeter || 3.2768
    const inBounds = (x: number, y: number) => x >= xMin && x <= xMax && y >= yMin && y <= yMax
    const activeRunId = selectedRunId ?? actualTrack.find((p) => p.runId)?.runId ?? null
    const flightAltNear = (x: number, y: number) => {
      const gAlt = sampleMesh(mesh, x, y)
      let bestD2 = Infinity
      let bestAlt = gAlt + 35
      for (let i = 0; i < actualTrack.length; i += Math.max(1, Math.floor(actualTrack.length / 120))) {
        const p = actualTrack[i]
        const d2 = (p.x - x) * (p.x - x) + (p.y - y) * (p.y - y)
        if (d2 < bestD2) { bestD2 = d2; bestAlt = p.flightAlt }
      }
      return bestD2 <= (180 * upm) * (180 * upm) ? bestAlt : gAlt + 35
    }
    const rays2D: DiagRay2D[] = []
    const rays3D: DiagRay3D[] = []
    const points: DiagPoint[] = []

    const ingest = (items: Discovery[], isEgg: boolean) => {
      const matched = activeRunId ? items.filter((it) => it.run_id === activeRunId || it.evidence_run_id === activeRunId) : items
      const list = activeRunId ? matched : items.slice(0, 24)
      for (const item of list) {
        const t = typeof item.last_seen === 'number' ? item.last_seen : typeof item.first_seen === 'number' ? item.first_seen : undefined
        const pos = (Array.isArray(item.position) && item.position.length === 2 ? item.position : null)
          ?? (Array.isArray(item.estimated_position) && item.estimated_position.length === 2 ? item.estimated_position : null)
        const pose = (Array.isArray(item.player_pose) && item.player_pose.length === 2 ? item.player_pose : null)
          ?? (Array.isArray(item.estimated_player_pose) && item.estimated_player_pose.length === 2 ? item.estimated_player_pose : null)
        const w3 = item.world_3d_range

        // 2D 方位射线 + 动态扇区（严格按当前记录 activeRunId 过滤，避免混入其他轮次）
        const rawBt = Array.isArray(item.bearing_track) ? item.bearing_track : []
        const bt = activeRunId ? rawBt.filter((e) => !e.run_id || e.run_id === activeRunId) : rawBt
        if (bt.length > 0) {
          for (const entry of bt) {
            if (!Array.isArray(entry.pose) || entry.pose.length !== 2 || typeof entry.bearing_deg !== 'number') continue
            const [px, py] = entry.pose
            if (!inBounds(px, py)) continue
            const worldDeg = (90 - entry.bearing_deg + 360) % 360
            const rad = (worldDeg * Math.PI) / 180
            const rM = pos ? Math.max(15, Math.min(110, Math.hypot(pos[0] - px, pos[1] - py) / upm)) : 75
            const tx = px + Math.cos(rad) * rM * upm
            const ty = py + Math.sin(rad) * rM * upm
            const pz = flightAltNear(px, py)
            const tz = sampleMesh(mesh, Math.max(xMin, Math.min(xMax, tx)), Math.max(yMin, Math.min(yMax, ty)))
            rays2D.push({
              px, py, pz, tx, ty, tz,
              bearingDeg: worldDeg, radiusM: rM, isEgg,
              t: typeof entry.t === 'number' ? entry.t : t,
            })
          }
        } else if (pose && inBounds(pose[0], pose[1]) && (typeof item.bearing_deg === 'number' || typeof w3?.bearing_deg === 'number')) {
          const [px, py] = pose
          const worldDeg = typeof w3?.bearing_deg === 'number'
            ? w3.bearing_deg
            : (90 - Number(item.bearing_deg) + 360) % 360
          const rad = (worldDeg * Math.PI) / 180
          const rM = (typeof w3?.d_horiz_m === 'number' && w3.d_horiz_m > 3)
            ? w3.d_horiz_m
            : pos ? Math.max(15, Math.min(110, Math.hypot(pos[0] - px, pos[1] - py) / upm)) : 75
          const tx = px + Math.cos(rad) * rM * upm
          const ty = py + Math.sin(rad) * rM * upm
          const pz = flightAltNear(px, py)
          const tz = sampleMesh(mesh, Math.max(xMin, Math.min(xMax, tx)), Math.max(yMin, Math.min(yMax, ty)))
          rays2D.push({ px, py, pz, tx, ty, tz, bearingDeg: worldDeg, radiusM: rM, isEgg, t })
        }

        // 3D 浮标射线：起点严格贴合实际飞行航线高度，直连地面目标落点（修复高空漂浮与空中垂直折弯）
        const rawW3Hist = Array.isArray(item.world_3d_history) ? item.world_3d_history : []
        const w3Hist = activeRunId ? rawW3Hist.filter((h) => !h.run_id || h.run_id === activeRunId) : rawW3Hist
        if (w3Hist.length > 0) {
          for (const h of w3Hist) {
            const hp = (Array.isArray(h.player_pose) && h.player_pose.length === 2 ? h.player_pose : null) ?? pose
            const ht = (Array.isArray(h.target_xy) && h.target_xy.length === 2 ? h.target_xy : null) ?? pos
            if (!hp || !ht || !inBounds(hp[0], hp[1]) || !inBounds(ht[0], ht[1])) continue
            const pz = flightAltNear(hp[0], hp[1])
            const tGroundZ = sampleMesh(mesh, ht[0], ht[1])
            rays3D.push({
              px: hp[0], py: hp[1], pz, tx: ht[0], ty: ht[1], tz: tGroundZ, tGroundZ, isEgg,
              t: typeof h.t === 'number' ? h.t : t,
            })
          }
        } else if (w3 && pose && pos && inBounds(pose[0], pose[1]) && inBounds(pos[0], pos[1])) {
          const pz = flightAltNear(pose[0], pose[1])
          const tGroundZ = sampleMesh(mesh, pos[0], pos[1])
          rays3D.push({ px: pose[0], py: pose[1], pz, tx: pos[0], ty: pos[1], tz: tGroundZ, tGroundZ, isEgg, t })
        }

        // 发现落点（确认特殊奇波 / 确认蛋 / 疑似特殊奇波 / 疑似蛋）用于立起 2D 同款圆标
        if (pos && inBounds(pos[0], pos[1])) {
          const gz = sampleMesh(mesh, pos[0], pos[1])
          const isSus = item.discovery_state !== 'located' || Boolean(item.suspected)
          const kind: DiagPoint['kind'] = isEgg ? 'egg' : isSus ? 'suspected' : w3 ? 'confirmed_3d' : 'confirmed_2d'
          points.push({ x: pos[0], y: pos[1], z: gz, groundZ: gz, kind, isEgg, suspected: isSus, t })
        }
      }
    }

    ingest(sightingsQuery.data?.groups ?? [], false)
    ingest(eggsQuery.data?.groups ?? [], true)
    return { rays2D, rays3D, points }
  }, [mesh, actualTrack, selectedRunId, sightingsQuery.data, eggsQuery.data])

  const { markers, kiboCov, kiboTotal, eggCov, eggTotal } = useMemo(() => {
    if (!mesh || !geo) return { markers: [] as Point3DMarker[], kiboCov: 0, kiboTotal: 0, eggCov: 0, eggTotal: 0 }
    const [xMin, yMin, xMax, yMax] = mesh.bounds
    const upm = mesh.unitsPerMeter || 3.2768
    const visitedMap = viewerQuery.data?.visited ?? {}
    const visitedCoords: [number, number][] = []
    for (const sp of geo.spawns ?? []) {
      if (sp.point_id in visitedMap) visitedCoords.push([sp.x, sp.y])
    }
    const traj = viewerQuery.data?.trajectory ?? []
    const eggVisitRadius = (viewerQuery.data?.coverage?.radius_units ?? 0) > 0
      ? viewerQuery.data!.coverage.radius_units
      : 45 * upm
    const eggR2 = eggVisitRadius * eggVisitRadius
    const isEggVisitedToday = (ex: number, ey: number): boolean => {
      if (!traj.length) return false
      for (let i = 0; i < traj.length; i++) {
        const p = traj[i]
        const dx = ex - p.x, dy = ey - p.y
        if (dx * dx + dy * dy <= eggR2) return true
        if (i + 1 < traj.length && !traj[i + 1].break_before && traj[i + 1].segment_id === p.segment_id) {
          const q = traj[i + 1]
          const sx = q.x - p.x, sy = q.y - p.y
          const l2 = sx * sx + sy * sy
          if (l2 > 1e-6) {
            const t = Math.max(0, Math.min(1, ((ex - p.x) * sx + (ey - p.y) * sy) / l2))
            const px = p.x + t * sx, py = p.y + t * sy
            if ((ex - px) * (ex - px) + (ey - py) * (ey - py) <= eggR2) return true
          }
        }
      }
      return false
    }

    const out: Point3DMarker[] = []
    let kCov = 0, kTot = 0, eCov = 0, eTot = 0

    if (showSpawns) {
      const seen = new Set<string>()
      for (const p of displaySpawns(geo)) {
        const key = `${Math.round(p.x * 10)}:${Math.round(p.y * 10)}`
        if (seen.has(key)) continue
        seen.add(key)
        if (p.x < xMin || p.x > xMax || p.y < yMin || p.y > yMax) continue
        const meshZ = sampleMesh(mesh, p.x, p.y)
        const rawZ = typeof p.z === 'number' && Number.isFinite(p.z)
          ? p.z
          : (p as { habitat?: { z?: number | null } }).habitat?.z ?? null
        const pz = typeof rawZ === 'number' && Number.isFinite(rawZ) ? Math.max(rawZ, meshZ) : meshZ
        const visited =
          p.point_id in visitedMap ||
          visitedCoords.some(([vx, vy]) => Math.hypot(vx - p.x, vy - p.y) <= 3.0)
        kTot++
        if (visited) kCov++
        out.push({ x: p.x, y: p.y, z: pz, kind: 'kibo', covered: visited })
      }
    }

    if (showEggs) {
      const eggs = officialPointsQuery.data?.layers?.officialEggs ?? []
      for (const e of eggs) {
        const ex = e[0], ey = e[1], ezRaw = e[3]
        if (ex < xMin || ex > xMax || ey < yMin || ey > yMax) continue
        const meshZ = sampleMesh(mesh, ex, ey)
        const ez = typeof ezRaw === 'number' && Number.isFinite(ezRaw) ? Math.max(ezRaw, meshZ) : meshZ
        const visited = isEggVisitedToday(ex, ey)
        eTot++
        if (visited) eCov++
        out.push({ x: ex, y: ey, z: ez, kind: 'egg', covered: visited })
      }
    }

    return { markers: out, kiboCov: kCov, kiboTotal: kTot, eggCov: eCov, eggTotal: eTot }
  }, [mesh, geo, viewerQuery.data?.visited, viewerQuery.data?.trajectory, viewerQuery.data?.coverage?.radius_units, showSpawns, showEggs, officialPointsQuery.data])

  if (geometryQuery.isLoading) {
    return <div className="flex h-full items-center justify-center p-6 text-sm text-muted-foreground">正在加载 3D 地形数据…</div>
  }
  if (!mesh || !geo) {
    return <div className="flex h-full items-center justify-center p-6 text-sm text-muted-foreground">当前地图暂无可用 3D 地形数据。</div>
  }

  const fmtRunLabel = (modified: number, summary?: string, id?: string) => {
    const d = modified ? new Date(modified * 1000) : null
    const ts = d
      ? `${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')} ${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`
      : (id ?? '').slice(0, 8)
    return summary ? `${ts} · ${summary}` : ts
  }

  const floatingControls = (
    <div className="absolute top-3 right-3 z-20 flex flex-col items-end gap-2">
      <div className="flex items-center gap-1 rounded-full border border-white/15 bg-black/65 p-1 text-slate-100 shadow-lg backdrop-blur-md">
        <button
          type="button"
          className={`inline-flex h-7 items-center gap-1.5 rounded-full px-2.5 text-[11px] font-medium transition-colors ${
            panelOpen ? 'bg-primary text-primary-foreground' : 'hover:bg-white/10'
          }`}
          onClick={() => setPanelOpen((v) => !v)}
        >
          <SlidersHorizontal className="size-3.5" />
          <span>图层与参数</span>
        </button>
        <button
          type="button"
          disabled={actualTrack.length < 2}
          className={`inline-flex h-7 items-center gap-1 rounded-full px-2.5 text-[11px] font-medium transition-colors disabled:opacity-40 ${
            replayOpen ? 'bg-cyan-500 text-slate-950' : 'hover:bg-white/10'
          }`}
          title={actualTrack.length < 2 ? '当前记录暂无实际航迹可回放' : '开启 / 关闭 3D 飞行回放'}
          onClick={() => {
            setReplayOpen((v) => {
              const next = !v
              if (next) {
                setReplayProgress(0)
                setReplayPlaying(true)
              } else {
                setReplayPlaying(false)
              }
              return next
            })
          }}
        >
          <Play className="size-3" />
          <span>回放</span>
        </button>
        <button
          type="button"
          className="inline-flex size-7 items-center justify-center rounded-full text-slate-200 transition-colors hover:bg-white/10"
          title="重置 3D 视角"
          onClick={() => setResetTick((t) => t + 1)}
        >
          <RotateCcw className="size-3.5" />
        </button>
      </div>

      {panelOpen && (
        <div className="w-72 rounded-xl border border-white/15 bg-[#0f1722]/90 p-3 text-xs text-slate-100 shadow-2xl backdrop-blur-md">
          <div className="flex items-center justify-between border-b border-white/10 pb-2">
            <span className="font-semibold">3D 图层与显示参数</span>
            <button
              type="button"
              className="rounded-md p-0.5 text-slate-400 hover:bg-white/10 hover:text-white"
              onClick={() => setPanelOpen(false)}
            >
              <X className="size-3.5" />
            </button>
          </div>

          <div className="mt-2.5 space-y-3">
            {/* 1. 视野与航线 */}
            <div className="space-y-1.5">
              <div className="text-[10px] font-medium tracking-wide text-slate-400">航线与视野</div>
              {selectedRoute && (
                <div className="grid grid-cols-2 gap-1 rounded-lg bg-white/5 p-0.5">
                  <button
                    type="button"
                    className={`h-6 rounded-md text-[11px] font-medium transition-colors ${scope === 'route' ? 'bg-primary text-primary-foreground' : 'text-slate-300 hover:text-white'}`}
                    onClick={() => setScope('route')}
                  >
                    聚焦航线
                  </button>
                  <button
                    type="button"
                    className={`h-6 rounded-md text-[11px] font-medium transition-colors ${scope === 'full' ? 'bg-primary text-primary-foreground' : 'text-slate-300 hover:text-white'}`}
                    onClick={() => setScope('full')}
                  >
                    全图范围
                  </button>
                </div>
              )}
              <label className="flex cursor-pointer items-center justify-between py-0.5">
                <span className="text-slate-200">3D 球形通道</span>
                <Switch checked={showCorridor} onCheckedChange={setShowCorridor} />
              </label>
              <label className="flex cursor-pointer items-center justify-between py-0.5">
                <span className="text-slate-200">地面覆盖切面</span>
                <Switch checked={showGroundSlice} onCheckedChange={setShowGroundSlice} />
              </label>
              <label className="flex cursor-pointer items-center justify-between py-0.5">
                <span className={actualTrack.length < 2 ? 'text-slate-500' : 'text-slate-200'}>实际飞行航线</span>
                <Switch checked={showActualTrack} disabled={actualTrack.length < 2} onCheckedChange={setShowActualTrack} />
              </label>
              <label className="flex cursor-pointer items-center justify-between py-0.5">
                <span className={actualTrack.length < 2 ? 'text-slate-500' : 'text-slate-200'}>实际扫掠覆盖</span>
                <Switch checked={showActualCoverage} disabled={actualTrack.length < 2} onCheckedChange={setShowActualCoverage} />
              </label>
            </div>

            {/* 2. 点位与诊断 */}
            <div className="space-y-1.5 border-t border-white/10 pt-2.5">
              <div className="text-[10px] font-medium tracking-wide text-slate-400">点位与识别诊断</div>
              <label className="flex cursor-pointer items-center justify-between py-0.5">
                <span className="text-slate-200">奇波刷新点（同步 2D 配色）</span>
                <Switch checked={showSpawns} onCheckedChange={setShowSpawns} />
              </label>
              <label className="flex cursor-pointer items-center justify-between py-0.5">
                <span className="text-slate-200">奇波蛋点位（同步 2D 配色）</span>
                <Switch checked={showEggs} onCheckedChange={setShowEggs} />
              </label>
              <label className="flex cursor-pointer items-center justify-between py-0.5">
                <span className="text-slate-200">2D/3D 识别射线与扇区</span>
                <Switch checked={showReplayDiag} onCheckedChange={setShowReplayDiag} />
              </label>
            </div>

            {/* 3. 地形与高度参数 */}
            <div className="space-y-2 border-t border-white/10 pt-2.5">
              <div className="text-[10px] font-medium tracking-wide text-slate-400">地形与高度参数</div>
              {selectedRoute && (
                <div className="space-y-1.5">
                  <div className="grid grid-cols-2 gap-1 rounded-lg bg-white/5 p-0.5">
                    <button
                      type="button"
                      className={`h-6 rounded-md text-[11px] font-medium transition-colors ${altMode === 'route' ? 'bg-primary text-primary-foreground' : 'text-slate-300 hover:text-white'}`}
                      onClick={() => setAltMode('route')}
                    >
                      航线实际升降
                    </button>
                    <button
                      type="button"
                      className={`h-6 rounded-md text-[11px] font-medium transition-colors ${altMode === 'flat' ? 'bg-primary text-primary-foreground' : 'text-slate-300 hover:text-white'}`}
                      onClick={() => setAltMode('flat')}
                    >
                      统一高度试算
                    </button>
                  </div>
                  {altMode === 'flat' && (
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[11px] text-slate-400">离地高度</span>
                      <input
                        type="range"
                        min={5}
                        max={140}
                        step={1}
                        value={climbM}
                        onChange={(e) => setClimbM(Number(e.target.value))}
                        className="h-1.5 flex-1 accent-cyan-400"
                      />
                      <span className="w-10 text-right font-mono text-[11px] tabular-nums">+{climbM}m</span>
                    </div>
                  )}
                </div>
              )}
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] text-slate-400">起伏倍率</span>
                <input
                  type="range"
                  min={1}
                  max={3.5}
                  step={0.1}
                  value={exaggeration}
                  onChange={(e) => setExaggeration(Number(e.target.value))}
                  className="h-1.5 flex-1 accent-cyan-400"
                />
                <span className="w-10 text-right font-mono text-[11px] tabular-nums">{exaggeration.toFixed(1)}×</span>
              </div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] text-slate-400">高程着色</span>
                <input
                  type="range"
                  min={0}
                  max={0.85}
                  step={0.05}
                  value={tintBlend}
                  onChange={(e) => setTintBlend(Number(e.target.value))}
                  className="h-1.5 flex-1 accent-cyan-400"
                />
                <span className="w-10 text-right font-mono text-[11px] tabular-nums">{Math.round(tintBlend * 100)}%</span>
              </div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] text-slate-400">球体半径</span>
                <select
                  className="h-7 flex-1 rounded-md border border-white/15 bg-black/50 px-2 text-[11px] text-slate-100"
                  value={scanRadiusM}
                  onChange={(e) => setScanRadiusM(Number(e.target.value))}
                >
                  <option value={100}>100m 实测球</option>
                  <option value={78}>78m 规划宽</option>
                  <option value={50}>50m 标准</option>
                </select>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )

  return (
    <div className="flex h-full flex-col gap-2.5 p-3.5">
      {/* 单行精简顶栏：地图 + 航线 + 记录切换 + 视图模式 + 核心指标 */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b pb-2.5">
        <div className="flex min-w-0 items-center gap-2.5">
          <div className="grid size-8 shrink-0 place-items-center rounded-lg bg-primary/10 text-primary">
            <Mountain className="size-4" />
          </div>
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <h1 className="truncate text-sm font-semibold">{geo.name} · 3D 地形</h1>
              <div className="hidden items-center gap-1.5 font-mono text-[11px] tabular-nums sm:flex">
                {routeProfile && (
                  <span className={`rounded-md px-1.5 py-0.5 ${dangerPct > 0 ? 'bg-destructive/10 text-destructive' : 'bg-emerald-500/10 text-emerald-600 dark:text-emerald-400'}`}>
                    {Math.round(totalDistM)}m · 低空{dangerPct}%
                  </span>
                )}
                {(showSpawns || showEggs) && (
                  <span className="rounded-md bg-muted px-1.5 py-0.5 text-muted-foreground">
                    {showSpawns ? `奇波 ${kiboCov}/${kiboTotal}` : ''}
                    {showSpawns && showEggs ? ' · ' : ''}
                    {showEggs ? `蛋 ${eggCov}/${eggTotal}` : ''}
                  </span>
                )}
                {mode !== '2d' && (
                  <span className="rounded-md bg-muted px-1.5 py-0.5 text-muted-foreground">
                    {perf.fps} FPS
                  </span>
                )}
              </div>
            </div>
            <p className="truncate text-[11px] text-muted-foreground">
              {mesh.sourceLabel} · 海拔 {mesh.altMin.toFixed(0)}m～{mesh.altMax.toFixed(0)}m
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <select
            className="h-8 rounded-lg border bg-background px-2 text-xs"
            value={mapId}
            onChange={(e) => void setMapId(e.target.value)}
            aria-label="切换地图"
          >
            {[...(mapsQuery.data ?? [])]
              .sort((a, b) => (a.id === 'sprout_valley' ? -1 : b.id === 'sprout_valley' ? 1 : 0))
              .map((m) => (
                <option key={m.id} value={m.id}>{m.name}</option>
              ))}
          </select>

          <select
            className="h-8 max-w-[185px] rounded-lg border bg-background px-2 text-xs"
            value={selectedRouteId}
            onChange={(e) => {
              setUserPickedRoute(true)
              setSelectedRouteId(e.target.value)
            }}
            aria-label="切换参考航线"
          >
            <option value="__none__">不叠加规划航线</option>
            {routes.map((r) => (
              <option key={r.id} value={r.id}>{r.name}</option>
            ))}
          </select>

          <div className="relative flex items-center">
            <History className="pointer-events-none absolute left-2 size-3.5 text-muted-foreground" />
            <select
              className="h-8 max-w-[215px] rounded-lg border bg-background pr-2 pl-7 text-xs"
              value={selectedRunId ?? '__latest__'}
              onChange={(e) => {
                const v = e.target.value
                setSelectedRunId(v === '__latest__' ? null : v)
                setReplayProgress(0)
                setReplayPlaying(false)
              }}
              aria-label="切换巡航记录"
              title="切换历史巡航记录（同步切换实际航迹、射线与识别圆标）"
            >
              <option value="__latest__">最近一次巡航记录</option>
              {historyRuns.map((run) => (
                <option key={run.id} value={run.id}>
                  {fmtRunLabel(run.modified, run.route_summary, run.id)}
                </option>
              ))}
            </select>
          </div>

          <Segmented
            value={mode}
            onValueChange={(v) => setMode(v as ViewMode)}
            options={[
              { value: '3d', label: '3D' },
              { value: 'both', label: '对比' },
              { value: '2d', label: '2D' },
            ]}
          />
        </div>
      </div>

      <div className="grid min-h-0 flex-1 gap-3" style={{ gridTemplateColumns: mode === 'both' ? '1fr 1fr' : '1fr' }}>
        {mode !== '2d' && (
          <Terrain3DView
            mesh={mesh}
            textureImg={textureImg}
            samples={samples}
            actualTrack={actualTrack}
            markers={markers}
            diagnostics={diagnostics}
            scanRadiusM={scanRadiusM}
            showCorridor={showCorridor}
            showGroundSlice={showGroundSlice}
            showActualTrack={showActualTrack}
            showActualCoverage={showActualCoverage}
            showReplayDiag={showReplayDiag}
            replayOpen={replayOpen}
            replayProgress={replayProgress}
            replayPlaying={replayPlaying}
            replaySpeed={replaySpeed}
            onToggleReplayPlay={() => {
              if (replayProgress >= 0.995) setReplayProgress(0)
              setReplayPlaying((p) => !p)
            }}
            onChangeReplayProgress={(p) => {
              setReplayPlaying(false)
              setReplayProgress(p)
            }}
            onChangeReplaySpeed={setReplaySpeed}
            exaggeration={exaggeration}
            tintBlend={tintBlend}
            resetTick={resetTick}
            onPerf={onPerf}
            overlayControls={floatingControls}
          />
        )}
        {mode !== '3d' && (
          <Terrain2DProfileView
            mesh={mesh}
            textureImg={textureImg}
            samples={samples}
            totalDistM={totalDistM}
            tintBlend={tintBlend}
          />
        )}
      </div>
    </div>
  )
}
