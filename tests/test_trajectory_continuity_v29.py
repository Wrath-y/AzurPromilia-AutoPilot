"""显示连接专项：只读明确指定的1730点run，不启动引擎或访问其他记录。"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))
    from tools.offline_resources import limit_process_memory
    limit_process_memory(768)

from skibo.live_trajectory import PatrolObservationStream
from viewer.data import display_trajectory

RUN = 'b79f4e1ecd7a43fda1a032cddfc7da86'
MID = 'sprout_valley'
SOURCE = ROOT / 'out/recorded-tolerant-28-local-20261121/ready/data/checkpoints/short_full_patrol' / RUN / 'summary.json'
SOURCE_SHA = 'edd7cab178d240de3eb88402e41e11a09ee7f6be0169a57d76e5977b7e29d3b5'


def point(index, **extra):
    return dict(kind='input_track_fix', x=index * .8, y=0., seq=index + 1, frame_seq=index + 1,
                capture_timestamp=100. + index * .025, uncertainty_world=5., segment_id=1,
                source='input_track_sift', run_id=RUN, map_id=MID, route_id='route', phase='air',
                capture_clock='perf_counter', frame_clock='perf_counter', action_epoch=0, **extra)


def source():
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA:
        raise AssertionError('唯一run的SHA不匹配')
    report = json.loads(raw)
    assert len(report['trajectory']) == 1730 and report['map_id'] == MID
    return report


def page_all(report, limit):
    stream = PatrolObservationStream()
    task = NS(_first_report=report, _first_out=Path(RUN), exit_event=None)
    pages, after, stream_id = [], 0, None
    while True:
        page = stream.read(task, map_id=MID, after=after, stream_id=stream_id, limit=limit)
        pages.append(page)
        after, stream_id = page['next_seq'], page['stream_id']
        if not page['more']:
            return pages


def export(path):
    report = source()
    route = report['route_source']['route_ids'][0]
    projected = display_trajectory(report['trajectory'], MID, run_id=RUN, route_id=route)
    live = dict(report, finalized=False, trajectory=[])
    task = NS(_first_report=live, _first_out=Path(RUN), exit_event=None)
    stream = PatrolObservationStream()
    pages, after, stream_id = [], 0, None
    rows = report['trajectory']
    end, deadline = 0, rows[0]['capture_timestamp']
    while end < len(rows):
        deadline += .75
        next_end = end
        while next_end < len(rows) and rows[next_end]['capture_timestamp'] <= deadline:
            next_end += 1
        if next_end == end:
            continue
        live['trajectory'].extend(rows[end:next_end])
        end = next_end
        page = stream.read(task, running=True, map_id=MID, after=after, stream_id=stream_id)
        pages.append(page)
        after, stream_id = page['next_seq'], page['stream_id']
    payload = dict(run_id=RUN, map_id=MID, summary_sha256=SOURCE_SHA, raw=rows, projected=projected,
                   units_per_meter=report['units_per_meter'], bulk_pages=page_all(report, 512),
                   small_pages=page_all(report, 25), prefix_pages=pages)
    Path(path).write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(dict(export=str(path), points=len(rows), prefix_pages=len(pages),
                          bulk_pages=len(payload['bulk_pages']), source_sha256=SOURCE_SHA)))


class TrajectoryContinuityTests(unittest.TestCase):
    def test_forward_skipped_frames_and_action_changes_keep_short_display_connection(self):
        rows = [point(i) for i in range(4)]
        for row in rows[2:]:
            row.update(frame_seq=row['frame_seq'] + 3, action_epoch=1)
        before = deepcopy(rows)
        projected = display_trajectory(rows, MID, run_id=RUN)
        self.assertTrue(projected[0]['break_before'])
        self.assertTrue(all(not row.get('break_before') for row in projected[1:]))
        self.assertEqual(rows, before)

    def test_long_clock_gap_nonmonotonic_frame_and_missing_identity_stay_separate(self):
        for changes in ({'capture_timestamp': 101.}, {'capture_timestamp': 99.},
                        {'frame_seq': 1}, {'frame_seq': None}, {'run_id': None},
                        {'route_id': None}, {'phase': None}, {'capture_clock': 'unknown'}):
            with self.subTest(changes=changes):
                rows = [point(0), dict(point(1), action_epoch=1, **changes), point(2)]
                result = display_trajectory(rows, MID)
                # 无效原生行沿用既有拒绝资格；下一有效行必须留下断口。
                if changes in ({'frame_seq': None}, {'route_id': None}):
                    self.assertEqual(len(result), 2)
                    self.assertIn('start_or_invalid', result[-1]['break_reasons'])
                else:
                    self.assertTrue(result[1]['break_before'])

    def test_pause_context_tp_explicit_invalid_and_missing_trace_seq_stay_separate(self):
        for changes in ({'phase': 'ground'}, {'route_id': 'other'}, {'pause_epoch': 1},
                        {'anchor_epoch': 1}, {'resume_epoch': 1}, {'segment_id': 2},
                        {'source': 'other'}, {'frame_clock': 'other'}, {'seq': 3},
                        {'break_before': True}, {'kind': 'verified'}):
            with self.subTest(changes=changes):
                result = display_trajectory([point(0), dict(point(1), **changes)], MID)
                self.assertTrue(result[-1]['break_before'])
        result = display_trajectory([point(0), None, point(2)], MID)
        self.assertIn('start_or_invalid', result[-1]['break_reasons'])

    def test_same_coordinate_is_not_a_pause_or_added_observation(self):
        rows = [dict(point(i), x=2., y=3., action_epoch=i) for i in range(5)]
        result = display_trajectory(rows, MID)
        self.assertEqual(len(result), 5)
        self.assertEqual(sum(bool(row.get('break_before')) for row in result), 1)

    def test_actual_1730_points_only_tp_and_native_start_break(self):
        report = source()
        before = deepcopy(report)
        result = display_trajectory(report['trajectory'], MID, run_id=RUN)
        self.assertEqual(len(result), 1730)
        self.assertEqual([p['seq'] for p in result if p.get('break_before')], [1, 2])
        self.assertEqual(report, before)
        self.assertEqual(hashlib.sha256(SOURCE.read_bytes()).hexdigest(), SOURCE_SHA)

    def test_actual_512_and_25_point_pages_equal_full_projection(self):
        report = source()
        expected = display_trajectory(report['trajectory'], MID, run_id=RUN,
                                      route_id=report['route_source']['route_ids'][0])
        for limit in (25, 512):
            pages = page_all(report, limit)
            combined = [p for page in pages for p in page['points']]
            for point_row in combined:
                if 'break_reasons' in point_row:
                    point_row['break_reasons'] = [r for r in point_row['break_reasons'] if r != 'start']
            self.assertEqual(combined, expected)
            self.assertTrue(all(len(page['points']) <= limit for page in pages))

    def test_actual_stop_finalize_list_replacement_and_empty_poll_keep_source_rows(self):
        report = source()
        live = dict(report, finalized=False)
        task = NS(_first_report=live, _first_out=Path(RUN), exit_event=None)
        stream = PatrolObservationStream()
        first = stream.read(task, running=True, map_id=MID)
        live['finalized'] = True
        live['trajectory'] = list(live['trajectory'])
        replaced = stream.read(task, map_id=MID, stream_id=first['stream_id'], after=first['next_seq'])
        self.assertTrue(replaced['reset'])
        self.assertEqual(replaced['state'], 'finalized')
        self.assertEqual(len(replaced['points']), 512)
        empty = stream.read(task, map_id=MID, stream_id=replaced['stream_id'], after=1730)
        self.assertEqual(empty['points'], [])
        self.assertEqual(empty['state'], 'finalized')


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--export':
        export(sys.argv[2])
    else:
        unittest.main()
