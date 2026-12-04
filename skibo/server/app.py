"""FastAPI 后端：新前端（frontend/）唯一的数据入口。

业务逻辑复用 ``skibo.server.api.Api``（配置 schema、ViewerData、瓦片、门控），
这里只负责 HTTP 路由、WebSocket 推送、本机访问安全和静态文件托管。

安全模型（服务只绑 127.0.0.1）：
  * Host 头必须是 127.0.0.1 / localhost —— 挡 DNS rebinding；
  * 所有非 GET 请求与 WebSocket 必须携带会话令牌 —— 挡浏览器里其他网页的 CSRF；
    令牌由启动器随机生成，通过 URL ``?t=`` 交给前端，前端放进 ``X-Kibo-Token`` 头。
"""
from __future__ import annotations

import asyncio
import hmac
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from fastapi import FastAPI, HTTPException, Query, Request, Security, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.security import APIKeyHeader
import mimetypes
from fastapi.staticfiles import StaticFiles

# Windows ?????? .js ??? text/plain??? WebView2 ?? ES module ???GitHub Issue #3?
mimetypes.add_type('application/javascript', '.js')
mimetypes.add_type('application/javascript', '.mjs')
mimetypes.add_type('text/css', '.css')
mimetypes.add_type('image/svg+xml', '.svg')
mimetypes.add_type('application/wasm', '.wasm')
from pydantic import BaseModel, Field, StrictBool, StrictInt, StrictStr, model_validator

from skibo.server.events import EventHub
from skibo.server.api import DESKTOP_LAYERS, RAINBOW, Api
from skibo.server.contract import COMMANDS, jsonable
from skibo.special_kibo_alarm import AlarmError, MAX_MP3_BYTES
from src.map.patrol_routes import MAX_ROUTE_DOCUMENT_BYTES, RouteError
from src.map.map_upload import MAX_MAP_REQUEST

ALLOWED_HOSTS = {'127.0.0.1', 'localhost'}
TOKEN_HEADER = 'x-kibo-token'
PATROL_TOKEN = Security(APIKeyHeader(name=TOKEN_HEADER, scheme_name='KiboToken'))


class EngineCommandBody(BaseModel):
    expected_perception: StrictStr | None = None
    recovery_token: StrictStr | None = None
    mode: StrictStr | None = None
    map_id: StrictStr | None = None
    route_id: StrictStr | None = None
    launch_token: StrictStr | None = None

    @model_validator(mode='after')
    def require_full_recorded_follow_request(self):
        fields = {'mode', 'map_id', 'route_id', 'launch_token'}
        if self.model_fields_set & fields and any(getattr(self, field) is None for field in fields):
            raise ValueError('录制跟飞需要模式、地图、航线与启动许可。')
        return self


class RecordingStartBody(BaseModel):
    map_id: StrictStr
    takeoff_mode: StrictStr


class RecordingSessionBody(BaseModel):
    session_id: StrictStr


class RecordingDraftBody(RecordingSessionBody):
    smoothing: StrictInt | None = None
    segment: StrictInt | None = None  # 12 版调用方兼容，新面板默认生成整场。

    @model_validator(mode='after')
    def validate_preview(self):
        if self.segment is not None and (self.segment < 1 or self.smoothing is not None):
            raise ValueError('整场平滑度与旧版分段参数不能混用')
        if self.smoothing is not None and not 0 <= self.smoothing <= 100:
            raise ValueError('平滑与精简强度须在 0～100 之间')
        return self


class RecordingSaveMacroBody(RecordingSessionBody):
    mode: StrictStr = 'macro'
    smoothing: StrictInt = 50

    @model_validator(mode='after')
    def validate_macro(self):
        if self.mode not in ('macro', 'both'):
            raise ValueError('保存模式须为 macro 或 both')
        if not 0 <= self.smoothing <= 100:
            raise ValueError('平滑与精简强度须在 0～100 之间')
        return self


class ResourceSetupBody(BaseModel):
    package_ids: list[StrictStr]
    source: StrictStr | None = None


class UpdateDownloadBody(BaseModel):
    url: StrictStr
    file_name: StrictStr = ''


class SpecialKiboAlarmBody(BaseModel):
    enabled: StrictBool


class ConfigSetBody(BaseModel):
    key: str
    value: Any = None


class ConfigResetBody(BaseModel):
    key: str | None = None


class PatrolSelectionBody(BaseModel):
    route_ids: list[StrictStr] = Field(min_length=1)


class TakeoffConfirmBody(BaseModel):
    mode: StrictStr


class MapExplorationBody(BaseModel):
    choice: str | None = None
    mask: StrictBool | None = None

    @model_validator(mode='after')
    def require_choice_or_mask(self):
        if self.choice is None and self.mask is None:
            raise ValueError('请提供探索度或掩膜设置')
        if self.choice is not None and self.choice not in ('high', 'low'):
            raise ValueError('探索度必须选择高或低')
        return self


class RouteSaveBody(BaseModel):
    route: dict[str, Any]
    activate: StrictBool = False

    @model_validator(mode='before')
    @classmethod
    def accept_bare_route(cls, value):
        # 同时接受裸 route + activate，以及显式的 {route, activate} 请求体。
        if isinstance(value, dict) and 'route' not in value:
            return {'route': {key: item for key, item in value.items() if key != 'activate'},
                    'activate': value.get('activate', False)}
        return value


class PlaybackCheckBody(BaseModel, extra='forbid'):
    route: dict[str, Any]


class RecordedFollowPreflightBody(BaseModel, extra='forbid'):
    route_id: StrictStr
    use_patrol_selection: StrictBool = False


class RecordedEditPreviewBody(BaseModel, extra='forbid'):
    route: dict[str, Any]
    candidate: dict[str, Any]


class RecordedVerticalPreviewBody(BaseModel, extra='forbid'):
    route: dict[str, Any]
    source_id: StrictStr
    start: float | None
    seconds: float | None

    @model_validator(mode='before')
    @classmethod
    def validate_numbers(cls, value):
        if isinstance(value, dict) and any(value.get(key) is not None and type(value[key]) not in (float, int)
                                           for key in ('start', 'seconds')):
            raise ValueError('起始位置和持续时间必须为数字。')
        return value


class ShapePreviewBody(BaseModel):
    route: dict[str, Any]
    low: StrictInt
    high: StrictInt
    wanted: StrictInt
    tolerance: float


class DiagExportBody(BaseModel, extra='forbid'):
    run_id: StrictStr | None = None
    run_ids: list[StrictStr] | None = None
    open_folder: StrictBool = True


class DiscoveryEvidenceExportBody(BaseModel, extra='forbid'):
    map_id: StrictStr
    items: list[dict[str, Any]]
    run_ids: list[StrictStr] = []


class RouteResetBody(BaseModel):
    route_id: str | None = None


class RouteGenerateBody(BaseModel):
    scope: str = 'pending'


class RouteReportBody(BaseModel):
    run_id: str
    route_id: str


class ArchiveBody(BaseModel):
    action: str
    ids: list[str]


class DismissBody(BaseModel):
    kind: str = 'sightings'
    action: str = 'hide'
    refs: list[Any] = []


def _ok(obj: Any) -> JSONResponse:
    return JSONResponse(jsonable(obj))


def _route_call(fn, *args):
    try:
        return _ok(fn(*args))
    except KeyError as exc:
        raise HTTPException(404, '地图或航线不存在。') from exc
    except RouteError as exc:
        detail = f'航线操作失败：{exc}'
        if exc.issues and exc.issues[0]['message'] not in detail:
            detail += f"（{exc.issues[0]['message']}）"
        try:
            import logging
            mid_arg = args[0] if args else None
            raw_arg = args[1] if len(args) > 1 else None
            r_obj = raw_arg.get('route') if isinstance(raw_arg, dict) and isinstance(raw_arg.get('route'), dict) else raw_arg
            wps = (r_obj.get('waypoints') or [])[:3] if isinstance(r_obj, dict) else []
            wps_brief = [(w.get('x'), w.get('y')) for w in wps if isinstance(w, dict)]
            logging.getLogger('skibo.server').warning(
                'RouteError in %s(mid=%r, doc_map=%r, rid=%r, wps0_2=%r): %s | issues=%r',
                getattr(fn, '__name__', repr(fn)),
                mid_arg,
                raw_arg.get('map_id') if isinstance(raw_arg, dict) else None,
                r_obj.get('id') if isinstance(r_obj, dict) else None,
                wps_brief,
                detail,
                exc.issues,
            )
        except Exception:
            pass
        return JSONResponse({'detail': detail, 'issues': exc.issues}, status_code=400)
    except (ValueError, TypeError) as exc:
        raise HTTPException(400, f'航线操作失败：{exc}') from exc
    except OSError as exc:
        raise HTTPException(500, '航线文件读写失败，请检查文件权限与磁盘状态。') from exc


def create_app(runtime, root: Path, *, token: str, readonly: bool | None = None,
               static_dir: Path | None = None, allow_resource_install: bool = False) -> FastAPI:
    root = Path(root)
    api = Api(runtime, root, readonly=readonly)
    api.resource_install_enabled = allow_resource_install
    api.frontend_dir = Path(static_dir).resolve() if static_dir is not None else None
    hub = EventHub(runtime, on_poll=api.poll_special_kibo_alarm
                   if not api.readonly and getattr(runtime, 'simulate', True) is False else None)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        api.warmup_async()
        hub.start(asyncio.get_running_loop())
        try:
            yield
        finally:
            api.special_kibo_alarm.close()
            api.close_recording()
            api.close_manual_observation()
            api.close_resource_setup()
            api.close_map_display()
            hub.stop()

    app = FastAPI(title='AzurPromilia-AutoPilot API', version='v0.2.4-79', lifespan=lifespan)
    app.state.api = api
    app.state.hub = hub
    from skibo.github_update import CURRENT_VERSION, UpdateDownloader, check_github_updates
    update_downloader = UpdateDownloader(api.root)

    def token_ok(value: str | None) -> bool:
        return bool(value) and hmac.compare_digest(str(value), token)

    @app.middleware('http')
    async def guard(request: Request, call_next):
        host = (request.headers.get('host') or '').rsplit(':', 1)[0].strip('[]')
        if host not in ALLOWED_HOSTS:
            return JSONResponse({'ok': False, 'error': 'forbidden host'}, 403)
        read_path = request.url.path.rstrip('/')
        protected_read = (read_path.startswith('/api/map-icons/')
                          or read_path.startswith('/api/runs/export/')
                          or read_path in ('/api/environment', '/api/perception/models', '/api/setup/resources',
                                           '/api/recording', '/api/manual-observation', '/api/special-kibo-alarm',
                                           '/api/updates/check', '/api/updates/download/status')
                          or (read_path.startswith('/api/maps/') and
                              (read_path.endswith(('/trial-discoveries', '/observations')) or '/discovery-images/' in read_path)))
        if (protected_read or request.method not in ('GET', 'HEAD', 'OPTIONS')) and not token_ok(request.headers.get(TOKEN_HEADER)):
            return JSONResponse({'ok': False, 'error': 'missing or invalid token'}, 401)
        return await call_next(request)

    # ── 引擎 ────────────────────────────────────────────────

    @app.get('/api/health')
    def health():
        from src.tasks.recorded_follow import FOCUS_WAIT_SECONDS
        simulated = bool(getattr(runtime, 'simulate', False))
        return {'ok': True, 'readonly': api.readonly, 'simulate': simulated, 'clients': hub.clients,
                'native_window': api.desktop_chrome is not None, 'build': api.identity.summary(),
                **({} if simulated else {'recorded_follow_focus_wait_s': FOCUS_WAIT_SECONDS,
                                         'recorded_follow_auto_focus': True})}

    @app.get('/api/environment')
    def environment():
        return JSONResponse(api.environment(), headers={'Cache-Control': 'no-store'})

    @app.get('/api/updates/check')
    def updates_check():
        try:
            ver = (api.identity.summary().get('app_version') or CURRENT_VERSION)
            result = check_github_updates(ver)
        except RuntimeError as exc:
            raise HTTPException(502, str(exc)) from exc
        return JSONResponse(result, headers={'Cache-Control': 'no-store'})

    @app.post('/api/updates/download')
    def updates_download_start(body: UpdateDownloadBody):
        if api.readonly:
            raise HTTPException(403, '只读模式下不可下载更新包')
        try:
            result = update_downloader.start(body.url, body.file_name)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(400, str(exc)) from exc
        return JSONResponse(result, headers={'Cache-Control': 'no-store'})

    @app.get('/api/updates/download/status')
    def updates_download_status():
        return JSONResponse(update_downloader.status(), headers={'Cache-Control': 'no-store'})

    @app.post('/api/updates/download/cancel')
    def updates_download_cancel():
        return JSONResponse(update_downloader.cancel(), headers={'Cache-Control': 'no-store'})

    @app.post('/api/updates/apply')
    def updates_apply():
        if api.readonly:
            raise HTTPException(403, '只读模式下不可安装更新')
        try:
            result = update_downloader.apply_downloaded()
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(400, str(exc)) from exc
        return JSONResponse(result, headers={'Cache-Control': 'no-store'})

    @app.post('/api/runs/export')
    def runs_export(body: DiagExportBody | None = None):
        if api.readonly:
            raise HTTPException(403, '只读模式下不可写出诊断包')
        from skibo.diag_export import export_diagnostic_bundle
        try:
            env_info = api.environment()
        except Exception:
            env_info = None
        try:
            result = export_diagnostic_bundle(
                root,
                run_id=body.run_id if body else None,
                run_ids=body.run_ids if body else None,
                environment=env_info,
                open_folder=bool(body.open_folder) if body else True,
            )
        except (ValueError, OSError) as exc:
            raise HTTPException(400, str(exc)) from exc
        return JSONResponse(result, headers={'Cache-Control': 'no-store'})

    @app.get('/api/runs/export/{filename}')
    def runs_export_download(filename: str):
        from skibo.diag_export import resolve_export_file
        try:
            target = resolve_export_file(root, filename)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        return FileResponse(target, media_type='application/zip', filename=target.name)

    @app.post('/api/discoveries/evidence-export')
    def discoveries_evidence_export(body: DiscoveryEvidenceExportBody):
        if api.readonly:
            raise HTTPException(403, '只读模式下不可写出证据诊断包')
        from skibo.diag_export import export_discovery_evidence_bundle
        try:
            env_info = api.environment()
        except Exception:
            env_info = None
        try:
            result = export_discovery_evidence_bundle(
                root,
                map_id=body.map_id,
                items=body.items,
                run_ids=body.run_ids,
                environment=env_info,
            )
        except (ValueError, OSError) as exc:
            raise HTTPException(400, str(exc)) from exc
        return JSONResponse(result, headers={'Cache-Control': 'no-store'})

    @app.get('/api/setup/resources')
    def resource_setup_status():
        return JSONResponse(api.resource_setup_status(), headers={'Cache-Control': 'no-store'})

    @app.post('/api/setup/resources/start')
    def resource_setup_start(body: ResourceSetupBody):
        if not 1 <= len(body.package_ids) <= 16:
            raise HTTPException(400, '每次请选择1～16项运行资源')
        try:
            result = api.resource_setup_start(body.package_ids, source=body.source)
        except (ValueError, RuntimeError, PermissionError) as exc:
            raise HTTPException(400, str(exc)) from exc
        return JSONResponse(result, headers={'Cache-Control': 'no-store'})

    @app.post('/api/setup/resources/cancel')
    def resource_setup_cancel():
        return JSONResponse(api.resource_setup_cancel(), headers={'Cache-Control': 'no-store'})

    @app.get('/api/perception/models')
    def perception_models():
        return JSONResponse(jsonable(api.perception_models()), headers={'Cache-Control': 'no-store'})

    @app.get('/api/snapshot')
    def snapshot():
        return _ok({'ok': True, 'snapshot': runtime.snapshot()})

    @app.post('/api/engine/{action}')
    def engine_command(action: str, body: EngineCommandBody | None = None):
        if action not in COMMANDS:
            raise HTTPException(400, f'unknown action: {action}; allowed: {list(COMMANDS)}')
        res = api.command(action, **(body.model_dump(exclude_none=True) if body else {}))
        res['snapshot'] = runtime.snapshot()
        return JSONResponse(jsonable(res), 200 if res.get('ok') else 400)

    @app.get('/api/gates')
    def gates():
        return _ok(api.gates())

    # ── 任务配置 ────────────────────────────────────────────

    @app.get('/api/ui-preferences')
    def ui_preferences():
        result = api.ui_preferences()
        return JSONResponse(result, status_code=200 if result.get('ok') else 400,
                            headers={'Cache-Control': 'no-store'})

    @app.post('/api/ui-preferences')
    def save_ui_preferences(body: dict[str, Any]):
        result = api.set_ui_preferences(body)
        return JSONResponse(result, status_code=200 if result.get('ok') else 400,
                            headers={'Cache-Control': 'no-store'})

    @app.get('/api/special-kibo-alarm')
    def read_special_kibo_alarm():
        try:
            return JSONResponse(api.special_kibo_alarm.read(), headers={'Cache-Control': 'no-store'})
        except AlarmError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post('/api/special-kibo-alarm')
    def save_special_kibo_alarm(body: SpecialKiboAlarmBody):
        return _ok(api.change_special_kibo_alarm(enabled=body.enabled))

    @app.post('/api/special-kibo-alarm/sound')
    async def save_special_kibo_alarm_sound(request: Request):
        content = bytearray()
        async for chunk in request.stream():
            if len(content) + len(chunk) > MAX_MP3_BYTES:
                raise HTTPException(413, '请选择不超过 5 MB 的 MP3 文件。')
            content.extend(chunk)
        try:
            filename = unquote(request.headers.get('x-alarm-filename', ''), errors='strict')
        except UnicodeError as exc:
            raise HTTPException(400, '无效的 MP3 文件名。') from exc
        return _ok(await asyncio.to_thread(api.change_special_kibo_alarm, filename=filename, audio=content))

    @app.delete('/api/special-kibo-alarm/sound')
    def reset_special_kibo_alarm_sound():
        return _ok(api.change_special_kibo_alarm(reset=True))

    @app.post('/api/special-kibo-alarm/test')
    def test_special_kibo_alarm_sound():
        return _ok(api.test_special_kibo_alarm())

    @app.get('/api/config/schema')
    def config_schema():
        return _ok(api.config_schema())

    @app.post('/api/config')
    def config_set(body: ConfigSetBody):
        return _ok(api.config_set(body.key, body.value))

    @app.post('/api/config/reset')
    def config_reset(body: ConfigResetBody):
        return _ok(api.config_reset(body.key))

    @app.post('/api/config/takeoff/confirm')
    def takeoff_confirm(body: TakeoffConfirmBody):
        return _ok(api.confirm_takeoff(body.mode))

    # ── 地图与记录 ──────────────────────────────────────────

    def recording_call(fn, *args):
        headers = {'Cache-Control': 'no-store'}
        try:
            return JSONResponse(fn(*args), headers=headers)
        except (ValueError, RuntimeError) as exc:
            return JSONResponse({'ok': False, 'error': str(exc)}, status_code=400, headers=headers)
        except Exception as exc:
            return JSONResponse({'ok': False, 'error': f'{type(exc).__name__}: {exc}'}, status_code=500, headers=headers)

    @app.get('/api/manual-observation')
    def manual_observation_status():
        return JSONResponse(api.manual_observation_read(), headers={'Cache-Control': 'no-store'})

    @app.get('/api/recording')
    def recording_status():
        return recording_call(api.recording_status)

    @app.post('/api/recording/start')
    def recording_start(body: RecordingStartBody):
        return recording_call(api.recording_start, body.map_id, body.takeoff_mode)

    @app.post('/api/recording/stop')
    def recording_stop(body: RecordingSessionBody):
        return recording_call(api.recording_stop, body.session_id)

    @app.post('/api/recording/cancel')
    def recording_cancel(body: RecordingSessionBody):
        return recording_call(api.recording_cancel, body.session_id)

    @app.post('/api/recording/saved-shape')
    def preview_saved_shape(body: ShapePreviewBody):
        return _route_call(api.preview_saved_shape, body.route, body.low, body.high, body.wanted, body.tolerance)

    @app.post('/api/recording/draft')
    def recording_draft(body: RecordingDraftBody):
        return recording_call(api.recording_draft, body.session_id, body.segment, body.smoothing)

    @app.post('/api/recording/save-macro')
    def recording_save_macro(body: RecordingSaveMacroBody):
        return recording_call(api.recording_save_macro, body.session_id, body.mode, body.smoothing)

    @app.get('/api/layers')
    def layers():
        return {'ok': True, 'rainbow': RAINBOW, 'layers': [
            {'key': k, 'label': lb, 'color': c, 'default': d, 'swatch': sw}
            for k, lb, c, d, sw in DESKTOP_LAYERS]}

    @app.get('/api/maps')
    def maps():
        return _ok(api.maps())

    @app.get('/api/maps/manage')
    def map_management():
        return _ok(api.map_management())

    @app.post('/api/maps/reload')
    def reload_maps():
        return _ok(api.reload_maps())

    @app.post('/api/maps/import')
    async def import_maps(request: Request):
        content = bytearray()
        async for chunk in request.stream():
            if len(content) + len(chunk) > MAX_MAP_REQUEST:
                raise HTTPException(413, '地图上传请求过大')
            content.extend(chunk)
        try:
            body = json.loads(content.decode('utf-8'))
            if not isinstance(body, dict) or any(type(body.get(key, default)) is not bool for key, default in [('preview', True), ('replace', False)]):
                raise ValueError('请求必须是对象，preview/replace必须为布尔值')
        except (UnicodeError, ValueError, RecursionError) as exc:
            raise HTTPException(400, '地图导入请求不是合法JSON对象') from exc
        return _ok(api.import_maps(body.get('files'), preview=body.get('preview', True),
                                   replace=body.get('replace', False), revision=body.get('revision')))

    @app.get('/api/maps/{mid}/exploration')
    def map_exploration(mid: str):
        return _ok(api.map_exploration(mid))

    @app.post('/api/maps/{mid}/exploration')
    def save_map_exploration(mid: str, body: MapExplorationBody):
        return _ok(api.map_exploration(mid, choice=body.choice, mask=body.mask))

    @app.get('/api/maps/{mid}/geometry')
    def map_geometry(mid: str):
        res = api.map_geometry(mid)
        # image_path / image 是本机绝对路径，前端不需要
        if res.get('ok'):
            for k in ('image', 'image_path', 'image_version'):
                res['map'].pop(k, None)
        return _ok(res)

    @app.get('/api/maps/{mid}/tiles')
    def tiles_meta(mid: str):
        return api.map_tiles_meta(mid)

    @app.get('/api/maps/{mid}/tiles/{z}/{x}/{y}')
    def tile(mid: str, z: int, x: int, y: int, v: str = ''):
        path = api.map_tile_path(mid, z, x, y, v)
        if path is None:
            raise HTTPException(404, 'tile not ready or source changed')
        media = {'.png': 'image/png', '.webp': 'image/webp'}.get(path.suffix.lower(), 'image/jpeg')
        cache = 'public, max-age=86400' if v else 'no-cache'
        return FileResponse(path, media_type=media, headers={'Cache-Control': cache})

    @app.get('/api/maps/{mid}/image')
    def map_image(mid: str, w: int = 2048,
                  x0: float | None = Query(None, ge=0, le=1, allow_inf_nan=False),
                  y0: float | None = Query(None, ge=0, le=1, allow_inf_nan=False),
                  x1: float | None = Query(None, ge=0, le=1, allow_inf_nan=False),
                  y1: float | None = Query(None, ge=0, le=1, allow_inf_nan=False)):
        region = None
        if any(v is not None for v in (x0, y0, x1, y1)):
            if any(v is None for v in (x0, y0, x1, y1)) or x0 >= x1 or y0 >= y1:
                raise HTTPException(422, 'invalid image region')
            region = (x0, y0, x1, y1)
        data, ctype = api.map_image(mid, w, region=region)
        if not data:
            raise HTTPException(404, 'map image unavailable')
        return Response(data, media_type=ctype, headers={'Cache-Control': 'public, max-age=600'})

    # ── 航线库：写请求仍统一经过令牌与 Host 中间件 ─────────

    @app.get('/api/maps/{mid}/routes')
    def routes(mid: str):
        return _route_call(api.route_store, mid)

    @app.post('/api/maps/{mid}/patrol/selection', operation_id='select_patrol_routes', dependencies=[PATROL_TOKEN])
    def select_patrol_routes(mid: str, body: PatrolSelectionBody):
        """设定执行地图并保存选中的巡航路线。"""
        result = api.config_set('地图', mid, patrol_routes=body.route_ids)
        if result['ok']:
            hub.publish({'type': 'config_changed'})
        return JSONResponse(jsonable(result), 200 if result['ok'] else 400)

    @app.post('/api/maps/{mid}/patrol/start', operation_id='start_patrol_routes', dependencies=[PATROL_TOKEN])
    def start_patrol_routes(mid: str, body: PatrolSelectionBody):
        """启动与当前选择一致的航点位巡航。"""
        result = api.command('start', expected_patrol=(mid, body.route_ids))
        hub.publish({'type': 'config_changed'})
        result['snapshot'] = runtime.snapshot()
        return JSONResponse(jsonable(result), 200 if result['ok'] else 400)

    @app.post('/api/maps/{mid}/routes')
    def save_routes(mid: str, body: RouteSaveBody):
        return _route_call(api.save_routes, mid, body.route, body.activate)

    @app.post('/api/maps/{mid}/routes/validate')
    def inspect_route(mid: str, body: RouteSaveBody):
        return _route_call(api.inspect_route, mid, body.route)

    @app.post('/api/maps/{mid}/routes/playback-check')
    def playback_check(mid: str, body: PlaybackCheckBody):
        return _route_call(api.playback_check, mid, body.route)

    @app.post('/api/maps/{mid}/routes/recorded-follow-preflight')
    def recorded_follow_preflight(mid: str, body: RecordedFollowPreflightBody):
        result = api.recorded_follow_preflight(mid, body.route_id, use_patrol_selection=body.use_patrol_selection)
        return JSONResponse(result, 200 if result['ok'] else 400, headers={'Cache-Control': 'no-store'})

    @app.post('/api/maps/{mid}/routes/recorded-edit-preview')
    def recorded_edit_preview(mid: str, body: RecordedEditPreviewBody):
        response = _route_call(api.recorded_edit_preview, mid, body.route, body.candidate)
        response.headers['Cache-Control'] = 'no-store'
        return response

    @app.post('/api/maps/{mid}/routes/recorded-vertical-preview')
    def recorded_vertical_preview(mid: str, body: RecordedVerticalPreviewBody):
        response = _route_call(api.recorded_vertical_preview, mid, body.route, body.source_id, body.start, body.seconds)
        response.headers['Cache-Control'] = 'no-store'
        return response

    @app.post('/api/maps/{mid}/routes/confirm-ground-space')
    def confirm_ground_space(mid: str, body: RouteSaveBody):
        return _route_call(api.confirm_ground_space, mid, body.route)

    @app.post('/api/maps/{mid}/routes/reset')
    def reset_routes(mid: str, body: RouteResetBody | None = None):
        return _route_call(api.reset_routes, mid, body.route_id if body is not None else None)

    @app.post('/api/maps/{mid}/routes/active')
    def select_recording_route(mid: str, body: RouteResetBody):
        return _route_call(api.set_active, mid, body.route_id)

    @app.post('/api/maps/{mid}/routes/{rid}/activate')
    def activate_route(mid: str, rid: str):
        return _route_call(api.set_active, mid, rid)

    @app.delete('/api/maps/{mid}/routes/{rid}')
    def delete_route(mid: str, rid: str):
        return _route_call(api.delete_route, mid, rid)

    @app.post('/api/maps/{mid}/routes/generate')
    def generate_route_previews(mid: str, body: RouteGenerateBody):
        return _route_call(api.generate_route_previews, mid, body.scope)

    @app.post('/api/maps/{mid}/routes/from-report')
    def route_draft_from_report(mid: str, body: RouteReportBody):
        return _route_call(api.route_draft_from_report, mid, body.run_id, body.route_id)

    @app.post('/api/maps/{mid}/routes/import')
    async def import_route(mid: str, request: Request):
        content = bytearray()
        async for chunk in request.stream():
            if len(content) + len(chunk) > MAX_ROUTE_DOCUMENT_BYTES:
                raise HTTPException(413, f'路线 JSON 不能超过 {MAX_ROUTE_DOCUMENT_BYTES // 1024} KiB。')
            content.extend(chunk)
        try:
            document = json.loads(content.decode('utf-8'))
        except (UnicodeDecodeError, ValueError, RecursionError) as exc:
            raise HTTPException(400, '路线 JSON 不是有效的 UTF-8 JSON。') from exc
        return await asyncio.to_thread(_route_call, api.import_route, mid, document)

    @app.get('/api/maps/{mid}/routes/{rid}/export')
    def export_route(mid: str, rid: str):
        response = _route_call(api.export_route, mid, rid)
        response.headers['Content-Disposition'] = f'attachment; filename="patrol-route-{rid}.json"'
        response.headers['Cache-Control'] = 'no-store'
        return response

    @app.get('/api/maps/{mid}/observations')
    def observation_delta(mid: str, stream: str | None = Query(None, max_length=64),
                          after: int = Query(0, ge=0), limit: int = Query(512, ge=1, le=512)):
        return JSONResponse(api.observation_delta(mid, stream_id=stream, after=after, limit=limit),
                            headers={'Cache-Control': 'no-store'})

    @app.get('/api/maps/{mid}/viewer')
    def viewer_state(mid: str, run: str | None = None):
        return _ok(api.viewer_state(mid, run))

    @app.get('/api/maps/{mid}/sightings')
    def sightings(mid: str):
        raw = api.sightings_json_bytes(mid)
        if raw is not None:
            return Response(raw, media_type='application/json')
        return _ok(api.sightings(mid))

    @app.get('/api/maps/{mid}/eggs')
    def eggs(mid: str):
        raw = api.eggs_json_bytes(mid)
        if raw is not None:
            return Response(raw, media_type='application/json')
        return _ok(api.eggs(mid))

    @app.get('/api/maps/{mid}/official-points')
    def official_points(mid: str):
        return _ok(api.official_points(mid))

    @app.get('/api/maps/{mid}/macro-plan')
    def macro_plan(mid: str):
        return _ok(api.macro_plan(mid))

    @app.get('/api/maps/{mid}/trial-discoveries')
    def trial_discoveries(mid: str):
        try:
            return JSONResponse(api.trial_discoveries(mid), headers={'Cache-Control': 'no-store'})
        except KeyError as exc:
            raise HTTPException(404, '地图不存在。') from exc
        except (OSError, ValueError, TypeError) as exc:
            raise HTTPException(503, '试验摘要暂时无法读取。') from exc

    @app.get('/api/maps/{mid}/discovery-images/{run_id}/{kind}/{source_id}')
    def discovery_image(mid: str, run_id: str, kind: str, source_id: str):
        try:
            data, media = api.discovery_image(mid, run_id, kind, source_id)
            return Response(data, media_type=media,
                            headers={'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff'})
        except (KeyError, OSError, ValueError, TypeError) as exc:
            raise HTTPException(404, '此来源图片缺失、已变化或不可读取。',
                                headers={'Cache-Control': 'no-store'}) from exc

    @app.get('/api/map-icons/{key}')
    def map_icon(key: str):
        result = api.map_icon(key)
        if result is None:
            raise HTTPException(404, '本地目录图标不可用', headers={'Cache-Control': 'no-store'})
        data, media = result
        return Response(data, media_type=media,
                        headers={'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff'})

    @app.get('/api/maps/{mid}/last-result')
    def last_result(mid: str):
        raw = api.last_result_json_bytes(mid)
        if raw is not None:
            return Response(raw, media_type='application/json', headers={'Cache-Control': 'no-store'})
        response = _ok(api.last_result(mid))
        response.headers['Cache-Control'] = 'no-store'
        return response

    @app.get('/api/maps/{mid}/reports')
    def report_index(mid: str):
        return _ok(api.report_index(mid))

    @app.post('/api/maps/{mid}/reports/archive')
    def archive_runs(mid: str, body: ArchiveBody):
        return _ok(api.archive_runs(mid, body.action, body.ids))

    @app.post('/api/maps/{mid}/dismiss')
    def dismiss(mid: str, body: DismissBody):
        return _ok(api.dismiss(mid, body.kind, body.action, body.refs))

    @app.get('/api/maps/{mid}/discovery-reviews')
    def discovery_reviews(mid: str):
        return _ok(api.discovery_reviews(mid))

    @app.post('/api/maps/{mid}/discovery-reviews')
    def set_discovery_review(mid: str, body: dict):
        return _ok(api.set_discovery_review(mid, str(body.get('key', '')), str(body.get('status', ''))))

    @app.get('/api/logs')
    def logs():
        return _ok(api.logs())

    @app.get('/api/native/window')
    def window_state():
        return _ok(api.window_state())

    @app.post('/api/native/window/{action}')
    def window_command(action: str):
        return _ok(api.window_command(action))

    @app.post('/api/native/open-output')
    def open_output():
        return _ok(api.open_output())

    @app.post('/api/app/restart')
    def restart_app():
        # 用户显式重启：写保护由令牌/Host中间件承担，业务在 Api.restart_app，不写用户数据。
        response = _ok(api.restart_app())
        response.headers['Cache-Control'] = 'no-store'
        return response

    # ── 外观 ────────────────────────────────────────────────

    @app.get('/api/appearance')
    def appearance():
        return _ok(api.appearance())

    @app.post('/api/appearance')
    def set_appearance(patch: dict):
        return _ok(api.set_appearance(patch))

    # ── 采集框架与成果统计 ──────────────────────────────────

    @app.get('/api/gathering')
    def get_gathering(map_id: str | None = None):
        return _ok(api.gathering_state(map_id))

    @app.post('/api/gathering/config')
    def set_gathering_config(patch: dict):
        return _ok(api.update_gathering_config(patch))

    @app.delete('/api/gathering/records')
    def clear_gathering():
        return _ok(api.clear_gathering_records())

    # ── 实时推送 ────────────────────────────────────────────

    @app.websocket('/api/ws')
    async def ws(socket: WebSocket):
        host = (socket.headers.get('host') or '').rsplit(':', 1)[0].strip('[]')
        if host not in ALLOWED_HOSTS or not token_ok(socket.query_params.get('t')):
            await socket.close(code=4401)
            return
        await socket.accept()
        q = hub.subscribe()
        try:
            await socket.send_json(jsonable({'type': 'state', 'data': runtime.snapshot()}))
            while True:
                try:
                    event = await asyncio.wait_for(q.get(), timeout=15)
                except asyncio.TimeoutError:
                    event = {'type': 'ping'}
                await socket.send_json(event)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            hub.unsubscribe(q)

    # ── 静态前端（frontend/dist）────────────────────────────

    if static_dir is not None and (static_dir / 'index.html').is_file():
        assets = static_dir / 'assets'
        if assets.is_dir():
            app.mount('/assets', StaticFiles(directory=assets), name='assets')
        index_html = static_dir / 'index.html'

        @app.get('/{path:path}', include_in_schema=False)
        def spa(path: str):
            if path.startswith('api/'):
                raise HTTPException(404, 'not found')
            target = (static_dir / path).resolve()
            if path and target.is_file() and static_dir.resolve() in target.parents:
                return FileResponse(target)
            return FileResponse(index_html, headers={'Cache-Control': 'no-store'})
    else:
        @app.get('/', include_in_schema=False)
        def no_frontend():
            return HTMLResponse('<p style="font-family:sans-serif">前端尚未构建：'
                                '<code>cd frontend && npm install && npm run build</code>，'
                                '或用 <code>python app_desktop.py --dev</code> 连接 Vite 开发服务器。</p>')

    return app
