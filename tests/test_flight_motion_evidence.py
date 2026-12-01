"""速度窗口用实测 XY；不连接设备。"""
from dataclasses import replace
import unittest

from src.autopilot.geometry import unit
from src.map.flight_corner import add
from src.map.flight_motion_evidence import Point, measure, source_chunks, summarize


def line():
    return [Point(i/10, (i, 0.), 1, 'air') for i in range(21)]


class MotionEvidenceTests(unittest.TestCase):
    def test_speed_uses_units_and_only_reports_observed_coverage(self):
        rows, rejected = measure([line()], 2., start=0., end=5.)
        self.assertEqual(rejected, 0)
        self.assertTrue(rows)
        self.assertTrue(all(abs(r['speed']-5.) < 1e-9 and r['course_rate'] == 0. for r in rows))
        self.assertEqual(summarize(rows, .4, 1.6)['status'], 'supported')
        missing = summarize(rows, 2., 5.)
        self.assertEqual((missing['status'], missing['windows'], missing['covered_s']), ('insufficient', 0, 0))
        self.assertIsNone(missing['course_rate_range_deg_s'])

    def test_breaks_and_context_are_not_interpolated(self):
        points = line()
        for broken in (points[:5]+points[10:], points[:10]+[replace(p, segment=2) for p in points[10:]],
                       points[:10]+[replace(p,phase='ground') for p in points[10:]], list(reversed(points))):
            with self.subTest(broken=broken[-1]):
                self.assertEqual(measure([broken],1.,start=0.,end=2.)[0], [])
        source = [dict(t=p.t,x=p.xy[0],y=p.xy[1],phase=p.phase,segment=p.segment)
                  for p in points[:5]+points[10:]]
        chunks = source_chunks(source)
        self.assertEqual(len(chunks),2)
        rows, _ = measure(chunks, 1., start=0.,end=2.)
        self.assertTrue(rows)
        self.assertTrue(all(r['start'] >= 1.-1e-9 for r in rows))

    def test_wraparound_and_low_displacement(self):
        points = [Point(i/10, (0.,0.),1,'air') for i in range(13)]
        xy = (0.,0.)
        for i in range(1,len(points)):
            xy = add(xy,unit(359. if i <= 6 else 1.),1.)
            points[i] = replace(points[i], xy=xy)
        rows, _ = measure([points], 1.,start=0.,end=1.2)
        edge = next(r for r in rows if abs(r['t']-.6)<1e-9)
        self.assertAlmostEqual(edge['course_rate'],2/.3)
        rows, _ = measure([[replace(p,xy=(0.,0.)) for p in points]], 1.,start=0.,end=1.2)
        self.assertTrue(rows)
        self.assertTrue(all(r['course_rate'] is None for r in rows))

    def test_rejected_interpolation_support_is_not_used(self):
        points = [replace(p,t=p.t+.02) for p in line()]
        rows, rejected = measure([points], 1., start=.7,end=1.3,accept=lambda p:p.t>=.7)
        self.assertEqual(rows,[])
        self.assertEqual(rejected,1)
