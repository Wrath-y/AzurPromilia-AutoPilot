import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Mountain, RotateCcw } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { api } from '@/lib/api'
import { useConfigItem, useGeometry, useMaps, useOfficialPoints, useRoutes } from '@/lib/queries'
import { useUi } from '@/stores/ui'
import type { ElevationField, Route } from '@/lib/types'
import {
  buildRouteElevationProfile,
  decodeTerrainHeightmap,
  sampleElevation,
  sampleTerrainHeightmap,
  type RouteProfilePoint,
} from '@/features/map/elevation-utils'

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
  markers,
  scanRadiusM,
  showCorridor,
  showGroundSlice,
  exaggeration,
  tintBlend,
  resetTick,
  onPerf,
}: {
  mesh: MeshData
  textureImg: HTMLImageElement | null
  samples: RouteProfilePoint[]
  markers: Point3DMarker[]
  scanRadiusM: number
  showCorridor: boolean
  showGroundSlice: boolean
  exaggeration: number
  tintBlend: number
  resetTick: number
  onPerf: (fps: number, ms: number) => void
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const camRef = useRef({ yaw: -0.68, pitch: 0.62, dist: 2.05, panX: 0, panZ: 0 })
  const stateRef = useRef({ samples, markers, scanRadiusM, showCorridor, showGroundSlice, exaggeration, tintBlend })
  stateRef.current = { samples, markers, scanRadiusM, showCorridor, showGroundSlice, exaggeration, tintBlend }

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
    const tubeColBuf = gl.createBuffer()!
    const corrLinePosBuf = gl.createBuffer()!
    const corrLineColBuf = gl.createBuffer()!
    const mkPosBuf = gl.createBuffer()!
    const mkColBuf = gl.createBuffer()!
    const mkSizeBuf = gl.createBuffer()!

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
    let builtMarkers: Point3DMarker[] | null = null
    let builtRadius = -1
    let lineVertCount = 0
    let wpVertCount = 0
    let sliceVertCount = 0
    let tubeVertCount = 0
    let corrLineVertCount = 0
    let mkVertCount = 0

    const rebuildGeometry = (exag: number, pts: RouteProfilePoint[], mks: Point3DMarker[], rScanM: number) => {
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
        const tCol: number[] = []
        const cLinePos: number[] = []
        const cLineCol: number[] = []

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
          const SEG = 14
          const SLICE_W = 6 // 7 samples across ground slice width
          const tubeRings: [number, number, number][][] = []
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

            // Tube ring (3D sphere cross-section perpendicular to flight heading)
            const ring: [number, number, number][] = []
            for (let k = 0; k < SEG; k++) {
              const ang = (k / SEG) * Math.PI * 2
              const ca = Math.cos(ang)
              const sa = Math.sin(ang)
              const wx = p.x + nx * (ca * rScanM * upm)
              const wy = p.y + ny * (ca * rScanM * upm)
              const wz = fAlt + sa * rScanM
              ring.push(to3D(wx, wy, wz, exag))
            }
            tubeRings.push(ring)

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
            const LAT = 8, LON = 14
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
                tPos.push(...a, ...c, ...b, ...b, ...c, ...d)
                for (let v = 0; v < 6; v++) tCol.push(0.22, 0.78, 0.98, 0.16)
              }
            }
          }

          // Connect tube rings (uniform sky-cyan, stencil buffer eliminates all overlap)
          for (let i = 0; i < tubeRings.length - 1; i++) {
            const r0 = tubeRings[i]
            const r1 = tubeRings[i + 1]
            for (let k = 0; k < SEG; k++) {
              const kn = (k + 1) % SEG
              const a = r0[k], b = r0[kn], c = r1[k], d = r1[kn]
              tPos.push(...a, ...c, ...b, ...b, ...c, ...d)
              for (let v = 0; v < 6; v++) tCol.push(0.22, 0.78, 0.98, 0.16)
            }
          }
          // Add smooth sphere caps at waypoints & ends (stencil-unioned, zero double-blend!)
          for (const p of pts) {
            if (p.wpIndex !== null) {
              pushSphere(p.x, p.y, Math.max(p.flightAlt, p.groundAlt + 1.2), rScanM)
            }
          }
          // Crisp spherical corridor edge contour rings + 4 longitudinal boundary ribs so edges are clearly legible
          const ringStep = Math.max(1, Math.floor(tubeRings.length / 26))
          for (let i = 0; i < tubeRings.length; i++) {
            const ring = tubeRings[i]
            if (i === 0 || i === tubeRings.length - 1 || i % ringStep === 0) {
              for (let k = 0; k < SEG; k++) {
                const a = ring[k], b = ring[(k + 1) % SEG]
                cLinePos.push(...a, ...b)
                cLineCol.push(0.45, 0.88, 1.0, 0.45, 0.88, 1.0)
              }
            }
            if (i < tubeRings.length - 1) {
              const nextRing = tubeRings[i + 1]
              for (const ribIdx of [0, Math.floor(SEG / 4), Math.floor(SEG / 2), Math.floor((3 * SEG) / 4)]) {
                const a = ring[ribIdx % SEG], b = nextRing[ribIdx % SEG]
                cLinePos.push(...a, ...b)
                cLineCol.push(0.32, 0.82, 0.99, 0.32, 0.82, 0.99)
              }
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
        corrLineVertCount = cLinePos.length / 3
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
        gl.bindBuffer(gl.ARRAY_BUFFER, tubeColBuf)
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(tCol), gl.DYNAMIC_DRAW)
        gl.bindBuffer(gl.ARRAY_BUFFER, corrLinePosBuf)
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(cLinePos), gl.DYNAMIC_DRAW)
        gl.bindBuffer(gl.ARRAY_BUFFER, corrLineColBuf)
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(cLineCol), gl.DYNAMIC_DRAW)
      }

      if (mks !== builtMarkers || exagChanged) {
        builtMarkers = mks
        const mPos: number[] = []
        const mCol: number[] = []
        const mSize: number[] = []
        for (const m of mks) {
          const p3 = to3D(m.x, m.y, m.z + 2.2, exag)
          mPos.push(...p3)
          if (m.kind === 'egg') {
            if (m.covered) mCol.push(0.99, 0.84, 0.18, 0.98)
            else mCol.push(0.96, 0.26, 0.66, 0.98)
            mSize.push(m.covered ? 9.5 : 10.5)
          } else {
            if (m.covered) mCol.push(0.18, 0.90, 0.46, 0.94)
            else mCol.push(0.98, 0.46, 0.18, 0.90)
            mSize.push(m.covered ? 6.2 : 6.8)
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

      const { samples: curSamples, markers: curMarkers, scanRadiusM: curRadius, showCorridor: curCorr, showGroundSlice: curSlice, exaggeration: exag, tintBlend: tBlend } = stateRef.current
      rebuildGeometry(exag, curSamples, curMarkers, curRadius)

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
      if ((curSlice && sliceVertCount > 0) || (curCorr && tubeVertCount > 0)) {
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
        if (curCorr && tubeVertCount > 0) {
          gl.clearStencil(0)
          gl.clear(gl.STENCIL_BUFFER_BIT)
          gl.stencilFunc(gl.NOTEQUAL, 1, 0xff)
          gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE)
          bindAttr(alphaProg, 'aPos', tubePosBuf, 3)
          bindAttr(alphaProg, 'aCol', tubeColBuf, 4)
          gl.drawArrays(gl.TRIANGLES, 0, tubeVertCount)
        }
        gl.disable(gl.STENCIL_TEST)
        gl.depthMask(true)
        gl.disable(gl.BLEND)
      }

      // Draw crisp spherical corridor contour rings & edge ribs
      if (curCorr && corrLineVertCount > 0) {
        gl.useProgram(lineProg)
        gl.uniformMatrix4fv(gl.getUniformLocation(lineProg, 'uMvp'), false, mvp)
        bindAttr(lineProg, 'aPos', corrLinePosBuf, 3)
        bindAttr(lineProg, 'aCol', corrLineColBuf, 3)
        gl.drawArrays(gl.LINES, 0, corrLineVertCount)
      }

      // Draw route polyline & waypoints AFTER translucent corridor so they are always crisp & never buried
      if (lineVertCount > 0) {
        gl.useProgram(lineProg)
        gl.uniformMatrix4fv(gl.getUniformLocation(lineProg, 'uMvp'), false, mvp)
        bindAttr(lineProg, 'aPos', linePosBuf, 3)
        bindAttr(lineProg, 'aCol', lineColBuf, 3)
        gl.drawArrays(gl.LINES, 0, lineVertCount)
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

  return (
    <div className="relative flex h-full w-full flex-col overflow-hidden rounded-xl border bg-[#0f1722]">
      <canvas ref={canvasRef} className="h-full w-full cursor-grab active:cursor-grabbing" />
      <div className="pointer-events-none absolute top-2.5 left-2.5 rounded-lg bg-black/65 px-2.5 py-1.5 text-[11px] text-slate-100 backdrop-blur-sm">
        <div className="font-semibold">3D 地形模型（WebGL）</div>
        <div className="mt-0.5 text-slate-300">左键旋转 · 滚轮缩放 · 右键/Shift拖动平移 · 蓝线安全 / 红线低空(&lt;6m)</div>
        <div className="mt-0.5 flex flex-wrap items-center gap-2 text-[10px] text-slate-300">
          <span className="inline-flex items-center gap-1"><i className="inline-block size-2 rounded-full bg-emerald-400" />奇波(已扫)</span>
          <span className="inline-flex items-center gap-1"><i className="inline-block size-2 rounded-full bg-orange-500" />奇波(未扫)</span>
          <span className="inline-flex items-center gap-1"><i className="inline-block size-2.5 rounded-full bg-yellow-400" />蛋(已扫)</span>
          <span className="inline-flex items-center gap-1"><i className="inline-block size-2.5 rounded-full bg-pink-500" />蛋(未扫)</span>
        </div>
      </div>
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
  const mapsQuery = useMaps()
  const geometryQuery = useGeometry(mapId)
  const routesQuery = useRoutes(mapId)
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

  const routes: Route[] = useMemo(() => {
    const all = routesQuery.data?.route_store?.routes ?? []
    if (quickScanOn) {
      const filtered = all.filter((r) => !/^10[01]0\d\d$/.test(r.id))
      if (filtered.length > 0) return filtered
    }
    return all
  }, [routesQuery.data, quickScanOn])
  const activeRouteId = routesQuery.data?.route_store?.active_route_id ?? null
  const [selectedRouteId, setSelectedRouteId] = useState<string>('')
  const [scope, setScope] = useState<ScopeMode>('route')
  const [altMode, setAltMode] = useState<AltMode>('route')
  const [climbM, setClimbM] = useState(35)
  const [mode, setMode] = useState<ViewMode>('3d')
  const [exaggeration, setExaggeration] = useState(1.0)
  const [tintBlend, setTintBlend] = useState(0)
  const [scanRadiusM, setScanRadiusM] = useState<number>(quickScanOn ? 100 : 50)
  const [showCorridor, setShowCorridor] = useState(true)
  const [showGroundSlice, setShowGroundSlice] = useState(true)
  const [showSpawns, setShowSpawns] = useState(true)
  const [showEggs, setShowEggs] = useState(true)
  const [resetTick, setResetTick] = useState(0)
  const [perf, setPerf] = useState({ fps: 0, ms: 0 })
  const [textureImg, setTextureImg] = useState<HTMLImageElement | null>(null)

  useEffect(() => {
    setScanRadiusM(quickScanOn ? 100 : 50)
  }, [quickScanOn])

  const onPerf = useCallback((fps: number, ms: number) => setPerf({ fps, ms }), [])

  useEffect(() => {
    if (!routes.length) {
      setSelectedRouteId('')
      return
    }
    if (selectedRouteId === '__none__') return
    if (!selectedRouteId || !routes.some((r) => r.id === selectedRouteId)) {
      const patrolPick = patrolSelectedIds.find((rid) => routes.some((r) => r.id === rid))
      const fallback = patrolPick ?? (activeRouteId && routes.some((r) => r.id === activeRouteId) ? activeRouteId : routes[0].id)
      setSelectedRouteId(fallback)
    }
  }, [mapId, routes, patrolSelectedIds, activeRouteId, selectedRouteId])

  const selectedRoute: Route | null = useMemo(
    () => (selectedRouteId && selectedRouteId !== '__none__' ? routes.find((r) => r.id === selectedRouteId) ?? null : null),
    [routes, selectedRouteId],
  )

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

  const { markers, kiboCov, kiboTotal, eggCov, eggTotal } = useMemo(() => {
    if (!mesh || !geo) return { markers: [] as Point3DMarker[], kiboCov: 0, kiboTotal: 0, eggCov: 0, eggTotal: 0 }
    const [xMin, yMin, xMax, yMax] = mesh.bounds
    const upm = mesh.unitsPerMeter
    const r2 = scanRadiusM * scanRadiusM
    const checkPts: { x: number; y: number; z: number }[] = []
    if (samples.length) {
      const step = Math.max(1, Math.floor(samples.length / 240))
      for (let i = 0; i < samples.length; i += step) {
        const s = samples[i]
        checkPts.push({ x: s.x, y: s.y, z: Math.max(s.flightAlt, s.groundAlt + 1.2) })
      }
      const last = samples[samples.length - 1]
      checkPts.push({ x: last.x, y: last.y, z: Math.max(last.flightAlt, last.groundAlt + 1.2) })
    }
    const isCovered3D = (px: number, py: number, pz: number): boolean => {
      if (!checkPts.length) return false
      for (let i = 0; i < checkPts.length; i++) {
        const s = checkPts[i]
        const dx = (px - s.x) / upm
        const dy = (py - s.y) / upm
        if (dx * dx + dy * dy > r2) continue
        const dz = pz - s.z
        if (dx * dx + dy * dy + dz * dz <= r2) return true
      }
      return false
    }

    const out: Point3DMarker[] = []
    let kCov = 0, kTot = 0, eCov = 0, eTot = 0

    if (showSpawns) {
      const spawnSrc = [
        ...(geo.spawns ?? []),
        ...(geo.bosses ?? []),
        ...(geo.minor_bosses ?? []),
      ]
      for (const p of spawnSrc) {
        if (p.x < xMin || p.x > xMax || p.y < yMin || p.y > yMax) continue
        const pz = typeof p.z === 'number' && Number.isFinite(p.z) ? p.z : sampleMesh(mesh, p.x, p.y)
        const covered = isCovered3D(p.x, p.y, pz)
        kTot++
        if (covered) kCov++
        out.push({ x: p.x, y: p.y, z: pz, kind: 'kibo', covered })
      }
    }

    if (showEggs) {
      const eggs = officialPointsQuery.data?.layers?.officialEggs ?? []
      for (const e of eggs) {
        const ex = e[0], ey = e[1], ezRaw = e[3]
        if (ex < xMin || ex > xMax || ey < yMin || ey > yMax) continue
        const ez = typeof ezRaw === 'number' && Number.isFinite(ezRaw) ? ezRaw : sampleMesh(mesh, ex, ey)
        const covered = isCovered3D(ex, ey, ez)
        eTot++
        if (covered) eCov++
        out.push({ x: ex, y: ey, z: ez, kind: 'egg', covered })
      }
    }

    return { markers: out, kiboCov: kCov, kiboTotal: kTot, eggCov: eCov, eggTotal: eTot }
  }, [mesh, geo, samples, scanRadiusM, showSpawns, showEggs, officialPointsQuery.data])

  if (geometryQuery.isLoading) {
    return <div className="flex h-full items-center justify-center p-6 text-sm text-muted-foreground">正在加载 3D 地形数据…</div>
  }
  if (!mesh || !geo) {
    return <div className="flex h-full items-center justify-center p-6 text-sm text-muted-foreground">当前地图暂无可用 3D 地形数据。</div>
  }

  return (
    <div className="flex h-full flex-col gap-3 p-4">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b pb-3">
        <div className="flex items-center gap-2.5">
          <Mountain className="size-5 text-primary" />
          <div>
            <h1 className="text-sm font-semibold">
              {geo.name} · 3D 地形预览{selectedRoute ? `（${selectedRoute.name}）` : '（全图）'}
            </h1>
            <p className="text-[11px] text-muted-foreground">
              {mesh.sourceLabel} · 当前视野海拔 {mesh.altMin.toFixed(1)}m ~ {mesh.altMax.toFixed(1)}m · 渲染网格 {mesh.cols}×{mesh.rows}
            </p>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <select
            className="h-8 rounded-md border bg-background px-2 text-xs"
            value={mapId}
            onChange={(e) => void setMapId(e.target.value)}
          >
            {[...(mapsQuery.data ?? [])]
              .sort((a, b) => (a.id === 'sprout_valley' ? -1 : b.id === 'sprout_valley' ? 1 : 0))
              .map((m) => (
                <option key={m.id} value={m.id}>{m.name}</option>
              ))}
          </select>
          <select
            className="h-8 max-w-[220px] rounded-md border bg-background px-2 text-xs"
            value={selectedRouteId}
            onChange={(e) => setSelectedRouteId(e.target.value)}
          >
            <option value="__none__">仅看全图地形（不叠加航线）</option>
            {routes.map((r) => (
              <option key={r.id} value={r.id}>{r.name}</option>
            ))}
          </select>
          {selectedRoute && (
            <div className="flex items-center gap-1">
              <Button size="sm" variant={scope === 'route' ? 'default' : 'outline'} className="h-8 px-2.5 text-xs" onClick={() => setScope('route')}>
                聚焦航线
              </Button>
              <Button size="sm" variant={scope === 'full' ? 'default' : 'outline'} className="h-8 px-2.5 text-xs" onClick={() => setScope('full')}>
                全图
              </Button>
            </div>
          )}
          <div className="flex items-center gap-1">
            {([
              ['3d', '仅看 3D'],
              ['both', '3D + 2D对比'],
              ['2d', '仅看 2D剖面'],
            ] as const).map(([k, label]) => (
              <Button key={k} size="sm" variant={mode === k ? 'default' : 'outline'} className="h-8 px-2.5 text-xs" onClick={() => setMode(k)}>
                {label}
              </Button>
            ))}
          </div>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 rounded-xl border bg-muted/25 px-3.5 py-2 text-xs">
        {selectedRoute && (
          <div className="flex items-center gap-1.5">
            <Button size="sm" variant={altMode === 'route' ? 'default' : 'outline'} className="h-7 px-2 text-xs" onClick={() => setAltMode('route')}>
              航线实际升降
            </Button>
            <Button size="sm" variant={altMode === 'flat' ? 'default' : 'outline'} className="h-7 px-2 text-xs" onClick={() => setAltMode('flat')}>
              统一高度试算
            </Button>
            {altMode === 'flat' && (
              <label className="ml-1 flex items-center gap-1.5">
                <input
                  type="range"
                  min={5}
                  max={140}
                  step={1}
                  value={climbM}
                  onChange={(e) => setClimbM(Number(e.target.value))}
                  className="w-24 accent-primary"
                />
                <span className="w-12 font-mono tabular-nums">+{climbM}m</span>
              </label>
            )}
          </div>
        )}
        <label className="flex items-center gap-2">
          <span className="text-muted-foreground">起伏倍率</span>
          <input
            type="range"
            min={1}
            max={3.5}
            step={0.1}
            value={exaggeration}
            onChange={(e) => setExaggeration(Number(e.target.value))}
            className="w-20 accent-primary"
          />
          <span className="w-8 font-mono tabular-nums">{exaggeration.toFixed(1)}×</span>
        </label>
        <label className="flex items-center gap-2">
          <span className="text-muted-foreground">高程着色</span>
          <input
            type="range"
            min={0}
            max={0.85}
            step={0.05}
            value={tintBlend}
            onChange={(e) => setTintBlend(Number(e.target.value))}
            className="w-20 accent-primary"
          />
          <span className="w-8 font-mono tabular-nums">{Math.round(tintBlend * 100)}%</span>
        </label>
        <div className="flex flex-wrap items-center gap-1">
          <Button size="sm" variant={showCorridor ? 'default' : 'outline'} className="h-7 px-2 text-xs" onClick={() => setShowCorridor((v) => !v)}>
            3D 球通道
          </Button>
          <Button size="sm" variant={showGroundSlice ? 'default' : 'outline'} className="h-7 px-2 text-xs" onClick={() => setShowGroundSlice((v) => !v)}>
            地面切面
          </Button>
          <Button size="sm" variant={showSpawns ? 'default' : 'outline'} className="h-7 px-2 text-xs" onClick={() => setShowSpawns((v) => !v)}>
            奇波点
          </Button>
          <Button size="sm" variant={showEggs ? 'default' : 'outline'} className="h-7 px-2 text-xs" onClick={() => setShowEggs((v) => !v)}>
            奇波蛋
          </Button>
          <select
            className="h-7 rounded-md border bg-background px-1.5 text-xs"
            value={scanRadiusM}
            onChange={(e) => setScanRadiusM(Number(e.target.value))}
            title="3D 球体检测半径"
          >
            <option value={100}>100m 实测球</option>
            <option value={78}>78m 规划宽</option>
            <option value={50}>50m 标准</option>
          </select>
        </div>
        <Button size="sm" variant="ghost" className="h-7 px-2 text-xs" onClick={() => setResetTick((t) => t + 1)}>
          <RotateCcw className="mr-1 size-3.5" />
          重置视角
        </Button>
        <div className="ml-auto flex flex-wrap items-center gap-3 font-mono text-[11px] tabular-nums">
          {routeProfile && (
            <span className={dangerPct > 0 ? 'font-semibold text-destructive' : 'font-semibold text-emerald-600'}>
              航程 {Math.round(totalDistM)}m · 低空 {dangerPct}%
            </span>
          )}
          {selectedRoute && (showSpawns || showEggs) && (
            <span className="rounded-md bg-emerald-500/10 px-2 py-0.5 text-emerald-600 dark:text-emerald-400">
              {showSpawns ? `奇波 ${kiboCov}/${kiboTotal}` : ''}
              {showSpawns && showEggs ? ' · ' : ''}
              {showEggs ? `蛋 ${eggCov}/${eggTotal}` : ''}
            </span>
          )}
          {mode !== '2d' && (
            <span className="rounded-md bg-background px-2 py-0.5 text-muted-foreground">
              3D: {perf.fps} FPS · {perf.ms} ms/帧
            </span>
          )}
        </div>
      </div>

      <div className="grid min-h-0 flex-1 gap-3" style={{ gridTemplateColumns: mode === 'both' ? '1fr 1fr' : '1fr' }}>
        {mode !== '2d' && (
          <Terrain3DView
            mesh={mesh}
            textureImg={textureImg}
            samples={samples}
            markers={markers}
            scanRadiusM={scanRadiusM}
            showCorridor={showCorridor}
            showGroundSlice={showGroundSlice}
            exaggeration={exaggeration}
            tintBlend={tintBlend}
            resetTick={resetTick}
            onPerf={onPerf}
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
