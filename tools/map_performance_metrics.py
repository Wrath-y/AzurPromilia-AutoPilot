"""G14可离线复核的跟踪/资源口径；缺少证据不回退rAF或假帧率。"""
from __future__ import annotations

import math


def percentile(values, fraction):
    if not values:return None
    ordered=sorted(values)
    return ordered[min(len(ordered)-1,max(0,math.ceil(len(ordered)*fraction)-1))]


def trace_summary(events, begin, end):
    # 像素显示反馈包含页面静态背景刷新；地图运动以Renderer PipelineReporter中本屏幕帧为准。
    renderers={event['pid'] for event in events if event.get('name')=='process_name'
               and event.get('args',{}).get('name')=='Renderer'}
    pending={};frames=[];all_presentations=[]
    for event in events:
        if event.get('name')!='PipelineReporter' or event.get('pid') not in renderers:continue
        key=(event['pid'],json_key(event.get('id2')))
        if event.get('ph')=='b':pending[key]=event
        elif event.get('ph')=='e' and key in pending:
            start=pending.pop(key);state=start.get('args',{}).get('frame_reporter',{}).get('state','unknown')
            if begin<=event.get('ts',-1)<=end:
                all_presentations.append((event['ts'],state))
                if state=='STATE_PRESENTED_ALL':frames.append(event['ts'])
    frames=sorted(set(frames));all_presentations=sorted(set(all_presentations))
    intervals=[(b-a)/1000 for a,b in zip(frames,frames[1:])]
    frame_events=[event for event in events if event.get('name')=='FrameSequenceTrackerV3'
                  and event.get('ph')=='b' and event.get('args',{}).get('name') in ('JSAnimation','CanvasAnimation')]
    dropped=expected=0
    for item in frame_events:
        data=item.get('args',{}).get('args',{}).get('data',{})
        expected+=data.get('expected',0);dropped+=data.get('dropped_v3',0)
    renderer_main={(event.get('pid'),event.get('tid')) for event in events if event.get('name')=='thread_name'
                   and event.get('args',{}).get('name')=='CrRendererMain'}
    tasks=[event['dur']/1000 for event in events if event.get('name') in ('RunTask','ThreadControllerImpl::RunTask')
           and event.get('ph')=='X' and isinstance(event.get('dur'),(int,float))
           and (event.get('pid'),event.get('tid')) in renderer_main and begin<=event.get('ts',-1)<=end]
    return {'source':'Renderer PipelineReporter STATE_PRESENTED_ALL；不将桌面刷新当作页面更新',
            'presentation_evidence':len(frames)>=60,'frames_presented_all':len(frames),
            'frames_presented_partial':sum(state=='STATE_PRESENTED_PARTIAL' for _,state in all_presentations),
            'frames_dropped':sum(state=='STATE_DROPPED' for _,state in all_presentations),
            'frame_sequence_expected':expected,'frame_sequence_dropped':dropped,
            'frame_sequence_drop_rate':dropped/expected if expected else None,
            'frame_sequence_note':'整段JS/Canvas序列诊断可重叠且含跟踪边界，不当作唯一场景丢帧百分比',
            'window_seconds':max(0,(end-begin)/1e6),'interval_p50_ms':percentile(intervals,.5),
            'interval_p95_ms':percentile(intervals,.95),'interval_max_ms':max(intervals,default=None),
            'presented_fps':(len(frames)-1)*1e6/(frames[-1]-frames[0]) if len(frames)>1 else None,
            'intervals_over_33ms':sum(value>33.5 for value in intervals),
            'long_tasks_over_50ms':sum(value>50 for value in tasks),
            'max_renderer_task_ms':max(tasks,default=0),
            'smooth_60hz_target':bool(len(frames)>=60 and tasks and max(tasks)<=50 and
                                      (len(frames)-1)*1e6/(frames[-1]-frames[0])>=55 and
                                      percentile(intervals,.95)<=20 and sum(value>33.5 for value in intervals)<=max(1,len(intervals)*.02))}


def json_key(value):
    import json
    return json.dumps(value,sort_keys=True,separators=(',',':'))


def resource_summary(samples):
    if len(samples)<2:return {'ok':False,'reason':'缺少首尾资源样本'}
    first,last=samples[0],samples[-1]
    heap_first=first['metrics'].get('JSHeapUsedSize')
    heap_last=last['metrics'].get('JSHeapUsedSize')
    if not all(isinstance(value,(int,float)) and math.isfinite(value) for value in (heap_first,heap_last)):
        return {'ok':False,'reason':'缺少GC后JS堆指标'}
    heap_delta=heap_last-heap_first
    heap_peak=max(sample['metrics']['JSHeapUsedSize'] for sample in samples)-heap_first
    nodes_delta=last['dom']['nodes']-first['dom']['nodes']
    listeners_delta=last['dom']['jsEventListeners']-first['dom']['jsEventListeners']
    canvas_counts=[len(sample['scene']['canvases']) for sample in samples]
    maps_stable=all(sample['scene']['maps']==1 and sample['scene']['sameMap'] for sample in samples)
    static_stable=last['scene']['landmarksAdded']==0 and last['scene']['landmarksRemoved']==0
    # 24MiB用于查询缓存预热与报告页切换；同时检查DOM/监听器和Canvas，不把GC后堆当进程/GPU内存。
    stable=(heap_peak<=24*1024*1024 and nodes_delta<=max(100,first['dom']['nodes']*.02)
            and listeners_delta<=max(30,first['dom']['jsEventListeners']*.02)
            and len(set(canvas_counts))==1 and maps_stable and static_stable)
    return {'ok':bool(stable),'gc_heap_delta_bytes':heap_delta,'gc_heap_peak_growth_bytes':heap_peak,'nodes_delta':nodes_delta,
            'listeners_delta':listeners_delta,'canvas_counts':canvas_counts,'maps_stable':maps_stable,
            'static_landmarks_stable':static_stable,'samples':len(samples),
            'scope':'GC后JS堆/DOM/监听器与页面Canvas；不是进程私有字节或GPU显存',
            'heap_budget_bytes':24*1024*1024}


def validate_measurement(result, *, probe=False):
    """短探针可以诊断，但缺时长/规模/帧/资源等任一证据不能标持续验收。"""
    traces=result.get('traces',[])
    labels={trace.get('label') for trace in traces}
    trace_ok=(labels=={'initial','zoom','names','final'} and len(traces)==4 and
              all(trace.get('summary',{}).get('presentation_evidence') is True and
                  not trace.get('completion',{}).get('dataLossOccurred',False) for trace in traces))
    duration=result.get('actualSeconds')
    scope_ok=(result.get('workloadVerified') is True and isinstance(duration,(int,float)) and duration>=300
              and result.get('viewer_calls',0)>=140 and len(result.get('memory',[]))>=7)
    functional=result.get('ok') is True and not result.get('errors')
    resource_ok=result.get('resources',{}).get('ok') is True
    smooth=trace_ok and all(trace['summary'].get('smooth_60hz_target') is True for trace in traces)
    complete=bool(functional and trace_ok and scope_ok and resource_ok and not probe)
    return {'measurement_complete':complete,'trace_evidence_ok':bool(trace_ok),
            'resources_ok':resource_ok,'smooth_target_met':bool(smooth),
            'acceptance_ok':bool(complete and smooth),
            'probe_only':probe,'minimum_seconds':300,'minimum_viewer_reads':140}
