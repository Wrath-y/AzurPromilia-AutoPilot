"""角色箭头方向的有标签轮廓匹配；与镜头角推算无关。

大/小地图分别使用同一 data-root 的 SOUTH 素材，保留透明前景。
只搜索已知圆心/已验证玩家标记附近，不用 PCA 的符号猜测箭头尖端。
分数是形状相似度，不是已标定实机准确率；歧义/缺失素材一律拒绝。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
import threading

import cv2
import numpy as np

from src.image.arrow_heading import _rotate_template
from src.image.minimap_locator import ARROW_HSV_RANGE, minimap_frame


@dataclass(frozen=True)
class CharacterHeading:
    heading: float | None = None
    score: float = 0.
    direction_margin: float = 0.
    center: tuple[float,float] | None = None
    source: str = ''
    reason: str = '角色箭头证据不可用'
    method: str = ''
    uncertainty_deg: float = 12.
    foreground_pixels: int = 0
    diagnostics: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


class SilhouetteHeading:
    """输入为已标记方向的 BGRA 前景；模板与检测都使用完整前景/外圈精度。"""

    def __init__(self, reference, *, source_heading=270., scales=(.85,1.,1.15),
                 angle_step=5, min_score=.78, min_margin=.025):
        if (reference is None or reference.dtype!=np.uint8 or reference.ndim!=3
                or reference.shape[2]!=4 or np.count_nonzero(reference[:,:,3])<12):
            raise ValueError('角色箭头需要非空 BGRA 前景素材')
        if not scales or any(not .25<=s<=3. for s in scales):
            raise ValueError('箭头缩放候选非法')
        if type(angle_step) is not int or not 1<=angle_step<=30 or 360%angle_step:
            raise ValueError('箭头角度步长非法')
        if (isinstance(source_heading,bool) or not np.isfinite(source_heading)
                or not 0.<=min_score<=1. or not 0.<=min_margin<=1.):
            raise ValueError('箭头方向标签或门槛非法')
        self.source_heading=source_heading
        self.min_score,self.min_margin=min_score,min_margin
        self.bank=[]
        self._search_regions={}
        self._packed_regions={}
        self._cache_lock=threading.RLock()
        self.last_diagnostics={}
        color=reference[:,:,:3].astype(np.float32)
        alpha=reference[:,:,3].astype(np.float32)/255.
        for scale in scales:
            for angle in range(0,360,angle_step):
                _,mask=_rotate_template(color,alpha,angle,scale)
                binary=(mask>=.35).astype(np.float32)
                # 上下文不能裁掉；否则黄色地形里的任意箭头形子集会被误接受。
                template=np.pad(binary,3)
                support=cv2.dilate(template,np.ones((3,3),np.uint8))
                template.flags.writeable=support.flags.writeable=False
                self.bank.append((template,support,(source_heading+angle)%360.,float(template.sum())))

    def _regions(self, shape, center_tolerance):
        with self._cache_lock:
            return self._build_regions(shape,center_tolerance)

    def _build_regions(self, shape, center_tolerance):
        key=(shape,float(center_tolerance))
        if key in self._search_regions:
            return self._search_regions[key]
        ch,cw=shape
        center=((cw-1)/2.,(ch-1)/2.)
        entries=[]
        for template,support,heading,mass in self.bank:
            th,tw=template.shape
            if th>ch or tw>cw or mass<12:
                continue
            x0=max(0,int(np.ceil(center[0]-(tw-1)/2.-center_tolerance)))
            y0=max(0,int(np.ceil(center[1]-(th-1)/2.-center_tolerance)))
            x1=min(cw-tw,int(np.floor(center[0]-(tw-1)/2.+center_tolerance)))
            y1=min(ch-th,int(np.floor(center[1]-(th-1)/2.+center_tolerance)))
            if x1<x0 or y1<y0:
                continue
            yy,xx=np.mgrid[:y1-y0+1,:x1-x0+1]
            allowed=((xx+x0+(tw-1)/2.-center[0])**2
                     +(yy+y0+(th-1)/2.-center[1])**2<=center_tolerance**2)
            entries.append((template,support,heading,mass,x0,y0,x1,y1,allowed))
        # ROI数量本来很少，限制缓存防止任意诊断尺寸长期占用。
        if len(self._search_regions)>=4:
            self._search_regions.clear()
        self._search_regions[key]=entries
        return entries

    def _match_foreground(self, foreground, *, center_tolerance, source, method):
        pixels=int(np.count_nonzero(foreground))
        if pixels<12:
            return CharacterHeading(source=source,method=method,foreground_pixels=pixels,
                                    diagnostics={'failed_gate':'foreground_pixels'})
        # 原评分输入是0/1轮廓；预编译所有允许位置，用精确交集计数代替小相关调用。
        binary=np.all((foreground==0.) | (foreground==1.))
        key=(foreground.shape,float(center_tolerance))
        if binary and hasattr(np,'bitwise_count'):
            with self._cache_lock:
                if key not in self._packed_regions:
                    from src.image.heading_kernel import PackedSilhouettes
                    if len(self._packed_regions)>=2:
                        self._packed_regions.clear()
                    try:
                        self._packed_regions[key]=PackedSilhouettes(self._regions(*key))
                    except ValueError:
                        self._packed_regions[key]=None
                kernel=self._packed_regions[key]
            if kernel is not None:
                values=kernel.match(foreground)
                order=np.argsort(-values.scores,kind='stable')
                best=int(order[0])
                score=float(values.scores[best])
                heading=float(values.headings[best])
                rivals=np.abs((values.headings-heading+180.)%360.-180.)>=60.
                margin=score-float(np.max(values.scores[rivals],initial=0.))
                # 浮点相关在等分位置/模板上的舍入差会改变角度或center；边界交原实现。
                tied=(len(order)>1 and score-float(values.scores[order[1]])<=2e-6
                      or bool(values.position_ties[best]))
                if (not tied and abs(score-self.min_score)>2e-6
                        and abs(score-.95)>2e-6 and abs(margin-self.min_margin)>2e-6):
                    candidates=[(float(values.scores[i]),float(values.headings[i]),
                                 tuple(float(v) for v in values.centers[i])) for i in range(len(order))]
                    return self._candidate_result(candidates,pixels,source,method,'packed_binary')
        return self._match_foreground_reference(foreground,center_tolerance=center_tolerance,
                                                source=source,method=method)

    def _candidate_result(self,candidates,pixels,source,method,backend):
        if not candidates:
            return CharacterHeading(source=source,method=method,foreground_pixels=pixels,
                                    diagnostics={'failed_gate':'no_candidate','backend':backend})
        candidates.sort(key=lambda value:value[0],reverse=True)
        score,heading,position=candidates[0]
        rivals=[value[0] for value in candidates if abs((value[1]-heading+180.)%360.-180.)>=60.]
        margin=score-max(rivals,default=0.)
        accepted=score>=self.min_score and margin>=self.min_margin
        failed='score' if score<self.min_score else 'direction_margin' if margin<self.min_margin else None
        return CharacterHeading(heading if accepted else None,score,margin,position,source,
            '有标签角色箭头匹配通过' if accepted else '角色箭头形状不足或方向歧义',method,12.,pixels,
            dict(candidate_heading=heading,failed_gate=failed,backend=backend,
                 min_score=self.min_score,min_margin=self.min_margin))

    def _match_foreground_reference(self, foreground, *, center_tolerance, source, method):
        pixels=int(np.count_nonzero(foreground))
        if pixels<12:
            return CharacterHeading(source=source,method=method,foreground_pixels=pixels,
                                    diagnostics={'failed_gate':'foreground_pixels','backend':'reference'})
        near_foreground=cv2.dilate(foreground,np.ones((3,3),np.uint8))
        candidates=[]
        for template,support,heading,mass,x0,y0,x1,y1,allowed in self._regions(foreground.shape,center_tolerance):
            th,tw=template.shape
            local=foreground[y0:y1+th,x0:x1+tw]
            near=near_foreground[y0:y1+th,x0:x1+tw]
            overlap=cv2.matchTemplate(local,template,cv2.TM_CCORR)
            integral=cv2.integral(local)
            sums=(integral[th:,tw:]-integral[:-th,tw:]-integral[th:,:-tw]+integral[:-th,:-tw])
            near_recall=cv2.matchTemplate(near,template,cv2.TM_CCORR)
            near_precision=cv2.matchTemplate(local,support,cv2.TM_CCORR)
            recall=(.65*overlap+.35*near_recall)/mass
            precision=(.65*overlap+.35*near_precision)/np.maximum(sums,1.)
            response=2.*recall*precision/np.maximum(recall+precision,1e-6)
            response[~allowed]=-1.
            _,score,_,loc=cv2.minMaxLoc(response.astype(np.float32))
            if score>=0:
                candidates.append((min(1.,score),heading,(x0+loc[0]+(tw-1)/2.,y0+loc[1]+(th-1)/2.)))
        return self._candidate_result(candidates,pixels,source,method,'reference')

    def _joint_pose(self, masks, bright, plain, *, center_tolerance, source):
        """仅补足高亮层的方向竞争：三层必须支持同一个模板、尺度和位置。

        三层是同帧相关证据，不能当独立投票或使用导航预测角。已有通过分支不变。
        """
        dim, high = bright
        if (dim.heading is None or plain.heading is None or high.heading is not None
                or high.diagnostics.get('failed_gate') != 'direction_margin'
                or high.score < self.min_score):
            return None
        candidate = high.diagnostics.get('candidate_heading')
        if candidate is None or any(abs((heading-dim.heading+180.)%360.-180.) > 10.
                                    for heading in (candidate, plain.heading)):
            return None
        if any(value.center is None for value in (dim, high, plain)):
            return None
        centers = [np.asarray(value.center) for value in (dim, high, plain)]
        if any(np.linalg.norm(a-b) > 2. for a in centers for b in centers):
            return None
        key = (masks[0].shape, float(center_tolerance))
        with self._cache_lock:
            kernel = self._packed_regions.get(key)
        if kernel is None:
            return None
        # 每个候选先取三层最低分，再与所有非邻近方向竞争；不拼接不同位置的峰值。
        response = np.minimum.reduce([kernel.responses(mask) for mask in masks])
        values = kernel.reduce(response)
        best = int(np.argmax(values.scores))
        heading, score = float(values.headings[best]), float(values.scores[best])
        rivals = np.abs((values.headings-heading+180.)%360.-180.) >= 60.
        margin = score-float(np.max(values.scores[rivals], initial=0.))
        passed = (score > self.min_score+2e-6 and margin > self.min_margin+2e-6
                  and all(np.linalg.norm(values.centers[best]-center) <= 2. for center in centers)
                  and all(abs((heading-h+180.)%360.-180.) <= 10.
                          for h in (dim.heading, candidate, plain.heading)))
        detail = dict(accepted=passed, candidate_heading=heading, score=score, direction_margin=margin,
                      center=tuple(float(v) for v in values.centers[best]),
                      rule='minimum_score_at_shared_pose', layers=('v220', 'v235', 'full'),
                      min_score=self.min_score, min_margin=self.min_margin)
        if not passed:
            return detail
        detail['result'] = CharacterHeading(heading, score, margin, detail['center'], source,
            '完整轮廓与双高亮在同一位置排除竞争方向', 'joint_pose_silhouette',
            max(17., dim.uncertainty_deg, plain.uncertainty_deg), dim.foreground_pixels)
        return detail

    def match(self, crop, *, center_tolerance=4., source=''):
        self.last_diagnostics={}
        if (crop is None or crop.dtype != np.uint8 or crop.ndim != 3 or crop.shape[2] != 3
                or min(crop.shape[:2]) < 8):
            return CharacterHeading(source=source)
        if not np.isfinite(center_tolerance) or not 0. <= center_tolerance <= 8.:
            raise ValueError('箭头圆心容差非法')
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        # H/S窗口仍来自已标记素材，绝不扩大颜色范围。背景黄土同色但更暗；
        # 220/235两个更严格的V层须独立形状通过且方向一致，不能仅凭亮点给角度。
        gold = cv2.inRange(hsv, np.array(ARROW_HSV_RANGE[0],np.uint8),
                          np.array(ARROW_HSV_RANGE[1],np.uint8)) > 0
        bright, masks = [], []
        for limit in (220,235):
            mask = (gold & (hsv[:,:,2] >= limit)).astype(np.float32)
            masks.append(mask)
            bright.append(self._match_foreground(mask, center_tolerance=center_tolerance,
                           source=source, method=f'gold_highlight_v{limit}'))
        plain = self._match_foreground(gold.astype(np.float32), center_tolerance=center_tolerance,
                                      source=source, method='gold_full_silhouette')
        joint = None
        good = [value for value in bright if value.heading is not None]
        layers={name:dict(accepted=value.heading is not None,heading=value.heading,
                         score=value.score,direction_margin=value.direction_margin,
                         foreground_pixels=value.foreground_pixels,center=value.center,
                         **value.diagnostics)
                for name,value in zip(('v220','v235','full'),[*bright,plain])}
        def finish(result,gate=None,difference=None):
            diagnostics=dict(layers=layers,failed_gate=gate,highlight_difference_deg=difference)
            if joint is not None:
                diagnostics['joint_pose']={key:value for key,value in joint.items() if key!='result'}
            self.last_diagnostics=diagnostics
            return replace(result,diagnostics=diagnostics)
        if len(good) == 2:
            difference = abs((good[0].heading-good[1].heading+180.)%360.-180.)
            if difference > 10.:
                return finish(CharacterHeading(source=source, score=min(v.score for v in good),
                    reason='角色高亮前景的方向不一致', method='highlight_disagreement'),
                    'highlight_disagreement',difference)
            if (plain.heading is not None
                    and abs((plain.heading-good[0].heading+180.)%360.-180.) > 15.):
                return finish(CharacterHeading(source=source, reason='角色完整轮廓与高亮轮廓冲突',
                                        method='silhouette_disagreement'),'silhouette_disagreement',difference)
            # 同标签模板精确自检时保留全轮廓；真实帧优先两个高亮层的共同方向。
            if plain.heading is not None and plain.score >= .95:
                return finish(plain,difference=difference)
            best = min(good, key=lambda value:value.score)
            return finish(CharacterHeading(good[0].heading, best.score,
                min(v.direction_margin for v in good), good[0].center, source,
                '双高亮层角色轮廓与方向门控通过', 'dual_highlight_silhouette',
                12.+difference/2., good[0].foreground_pixels),difference=difference)
        if (plain.heading is not None and all(value.foreground_pixels < 12 for value in bright)):
            # 暗帧只有完整轮廓可用时仍允许严格旧形状门控；不能以高亮失败为由降分。
            return finish(plain)
        joint=self._joint_pose([*masks,gold.astype(np.float32)],bright,plain,
                               center_tolerance=center_tolerance,source=source)
        if joint is not None and joint.get('accepted'):
            return finish(joint['result'])
        return finish(CharacterHeading(source=source, score=max([plain.score,*[v.score for v in bright]]),
            direction_margin=max([plain.direction_margin,*[v.direction_margin for v in bright]]),
            reason='角色高亮不足、遮挡或方向未能交叉确认', method='highlight_unconfirmed',
            foreground_pixels=bright[0].foreground_pixels),'highlight_unconfirmed')


class CharacterHeadingReader:
    """只读素材与传入帧，绝不捕获或发键；不同地图 UI 的模板不互用。"""

    def __init__(self, resource_root):
        directory=Path(resource_root)/'assets/map'
        self.minimap=self.bigmap=None
        self.bigmap_mask=directory/'bigmap_arrow_south_mask.png'
        from src.image.detection_assets import read_image
        mini=read_image(directory/'minimap_arrow_south.png',cv2.IMREAD_UNCHANGED)
        if mini is not None and mini.ndim==3 and mini.shape[2]==4:
            self.minimap=SilhouetteHeading(mini)
        large=read_image(directory/'bigmap_arrow_south.png',cv2.IMREAD_COLOR)
        mask=read_image(directory/'bigmap_arrow_south_mask.png',cv2.IMREAD_GRAYSCALE)
        if large is not None and mask is not None and large.shape[:2]==mask.shape:
            self.bigmap=SilhouetteHeading(np.dstack((large,mask)),scales=(.5,.625,.75,.875,1.,1.125,1.25))

    def read(self, frame, *, source, center=None):
        if (frame is None or getattr(frame,'ndim',0)!=3 or frame.dtype!=np.uint8
                or frame.shape[2]!=3):
            return CharacterHeading(source=source)
        h,w=frame.shape[:2]
        matcher=self.minimap if source=='minimap_arrow' else self.bigmap if source=='bigmap_arrow' else None
        if matcher is None:
            return CharacterHeading(source=source,reason='该 UI 的已标记箭头素材缺失')
        if source=='minimap_arrow':
            center=minimap_frame(w,h).center_px
            radius=max(12,round(32*h/1080.))
        else:
            radius=48
        if center is None:
            return CharacterHeading(source=source,reason='大地图必须先验证玩家标记位置')
        x,y=map(lambda p:int(round(p)),center)
        if x-radius<0 or y-radius<0 or x+radius>=w or y+radius>=h:
            return CharacterHeading(source=source,reason='玩家箭头裁图不完整')
        crop=frame[y-radius:y+radius+1,x-radius:x+radius+1]
        if source=='bigmap_arrow':
            # 大地图复用已有前景/色彩双判据，使用该 data-root 的素材及已验证中心。
            from src.image.bigmap_marker import find_bigmap_marker
            result=find_bigmap_marker(crop,scales=(.5,.625,.75,.875,1.,1.125,1.25),
                                      mask_path=self.bigmap_mask,_position_gate=(radius,radius,2.5))
            best=result.candidates[0] if result.accepted and result.heading_accepted else None
            return (CharacterHeading(best.heading,best.score,best.direction_margin,best.center,source,
                                     '大地图已验证玩家箭头形状通过') if best else
                    CharacterHeading(source=source,reason=result.reason))
        raw_side=crop.shape[0]
        if raw_side!=65:
            crop=cv2.resize(crop,(65,65),interpolation=cv2.INTER_LINEAR)
        result=matcher.match(crop,center_tolerance=4.,source=source)
        if raw_side!=65 and result.center is not None:
            factor=(raw_side-1)/64.
            result=replace(result,center=(result.center[0]*factor,result.center[1]*factor),
                           method=result.method+'+ui_scale_normalized')
        return result
