// 装载真实查询实现，仅替换hook与网络边界；不接触用户数据或启动服务。
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { createRequire } from "node:module";
const require = createRequire(
  new URL("../frontend/package.json", import.meta.url),
);
const ts = require("typescript");
const asUrl = (s) =>
  `data:text/javascript;base64,${Buffer.from(s).toString("base64")}`;
const compile = async (name) =>
  ts.transpileModule(
    await readFile(
      new URL(`../frontend/src/lib/${name}.ts`, import.meta.url),
      "utf8",
    ),
    {
      compilerOptions: {
        module: ts.ModuleKind.ESNext,
        target: ts.ScriptTarget.ES2022,
      },
    },
  ).outputText;
const stopped = { enabled: false, running: false, paused: false };
const p = (globalThis.__archiveProbe = {
  mapId: "alpha",
  snapshot: stopped,
  remote: stopped,
  calls: [],
  invalidated: [],
  resets: [],
  maps: { data: [{ id: "alpha" }], isPending: false, error: null },
  selected: "old",
});
const queryStub =
  asUrl(`export const useQuery=(o)=>o.queryKey[0]==='maps'?globalThis.__archiveProbe.maps:o;
export const useIsMutating=()=>0;export const useMutation=(o)=>o;
export const useQueryClient=()=>({invalidateQueries:async(o)=>globalThis.__archiveProbe.invalidated.push(o.queryKey),
cancelQueries:async()=>{},resetQueries:async(o)=>globalThis.__archiveProbe.resets.push(o.queryKey)});`);
const apiStub =
  asUrl(`export const api=new Proxy({}, {get:(_,key)=>async(...args)=>{
const p=globalThis.__archiveProbe;p.calls.push([key,...args]);
if(p.fail===key)throw new Error('合成失败');if(key==='snapshot')return p.remote;
return p.result??{ok:true,changed:args.at(-1)?.length??1,map_id:'alpha'};}});`);
const engineStub = asUrl(
  `export const useEngine=(s)=>s(globalThis.__archiveProbe);useEngine.getState=()=>globalThis.__archiveProbe;`,
);
const uiStub = asUrl(
  `export const useUi=()=>({});useUi.getState=()=>({...globalThis.__archiveProbe,setRunId:(id)=>{globalThis.__archiveProbe.selected=id}});export const useRouteDraft=()=>({});`,
);
let program = await compile("queries");
for (const [name, url] of [
  ["@tanstack/react-query", queryStub],
  ["./api", apiStub],
  ["./map-readiness", asUrl(await compile("map-readiness"))],
  ["./patrol-state", asUrl(await compile("patrol-state"))],
  ["./live-state", asUrl(await compile("live-state"))],
  ["./config-writes", asUrl(await compile("config-writes"))],
  ["@/stores/engine", engineStub],
  ["@/stores/ui", uiStub],
  ["@/stores/routeDraft", uiStub],
])
  program = program
    .replaceAll(JSON.stringify(name), JSON.stringify(url))
    .replaceAll(`'${name}'`, JSON.stringify(url));
const hooks = await import(asUrl(program));
let checks = 0;
const eq = (a, b) => {
  assert.deepEqual(a, b);
  checks++;
};
const rejects = async (promise) => {
  await assert.rejects(promise);
  checks++;
};
const operation = { action: "archive", ids: ["old", "older"] };
const archive = hooks.useArchiveRuns("alpha");
const dismiss = hooks.useDismiss("alpha");
for (const state of [{ enabled: true }, { running: true }, { paused: true }]) {
  p.snapshot = { ...stopped, ...state };
  await rejects(archive.mutationFn(operation));
  await rejects(
    dismiss.mutationFn({ kind: "eggs", action: "dismiss", refs: ["egg"] }),
  );
}
eq(p.calls, []);
p.snapshot = stopped;
for (const state of [
  {},
  null,
  { ...stopped, paused: true },
  { ...stopped, enabled: true },
]) {
  p.remote = state;
  await rejects(archive.mutationFn(operation));
}
eq(
  p.calls.every(([key]) => key === "snapshot"),
  true,
);
p.remote = stopped;
p.fail = "snapshot";
await rejects(archive.mutationFn(operation));
delete p.fail;
p.mapId = "beta";
await rejects(archive.mutationFn(operation));
p.mapId = "alpha";
p.calls = [];
await archive.mutationFn(operation);
eq(p.calls, [
  ["snapshot"],
  ["archiveRuns", "alpha", "archive", ["old", "older"]],
]);
await archive.onSuccess({}, operation);
eq(p.selected, null);
eq(p.resets, [["viewer", "alpha"]]);
eq(p.invalidated, [["reports", "alpha"]]);
p.invalidated = [];
await dismiss.mutationFn({
  kind: "sightings",
  action: "restore",
  refs: ["exact-ref"],
});
dismiss.onSuccess({ ok: true });
eq(p.invalidated, [
  ["sightings", "alpha"],
  ["eggs", "alpha"],
  ["viewer", "alpha"],
]);
p.result = { ok: true, readonly: true };
await rejects(archive.mutationFn(operation));
await rejects(dismiss.mutationFn({ kind: "eggs", refs: ["egg"] }));
p.result = { ok: false, error: "写入失败" };
await rejects(archive.mutationFn(operation));
eq(hooks.useReports("alpha").enabled, true);
p.maps = { data: [], isPending: false, error: null };
eq(hooks.useReports("alpha").enabled, false);
assert.throws(() => hooks.useReports("alpha").queryFn());
checks++;
delete globalThis.__archiveProbe;
console.log(`列表归档查询：${checks}项断言通过`);
