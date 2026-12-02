import math
import unittest

import cv2
import numpy as np

from src.autopilot.geometry import MinimapRoi, angle_diff
from src.autopilot.guidance import GuidanceConfig, cross_track, lookahead, pursuit_course
from src.autopilot.localizer import CorridorImage, QUERY_HALF, SiftCorridorLocalizer
from src.autopilot.odometry import MinimapOdometry
from src.map.bearing_fix import triangulate
from src.map.special_kibo_sightings import _fuse_interior_samples


def _make_terrain(h=600, w=600, seed=76):
    rng = np.random.default_rng(seed)
    base = rng.normal(120.0, 28.0, (h, w)).astype(np.float32)
    smooth = cv2.GaussianBlur(base, (0, 0), 3.0)
    detail = cv2.GaussianBlur(rng.normal(0.0, 20.0, (h, w)).astype(np.float32), (0, 0), 1.0)
    img = np.clip(smooth + detail, 20, 200).astype(np.uint8)
    # 叠加道路与地形轮廓，模拟真实大地图
    for i in range(6):
        pts = np.array(
            [[int(40 + i * 90), 30], [int(80 + i * 80), 220], [int(30 + i * 85), 420], [int(95 + i * 75), 570]],
            np.int32,
        )
        cv2.polylines(img, [pts], False, int(155 + (i % 3) * 12), 4, cv2.LINE_AA)
    for cx, cy, rad in [(180, 190, 22), (340, 260, 18), (420, 380, 25), (240, 410, 20)]:
        cv2.circle(img, (cx, cy), rad, 70, -1, cv2.LINE_AA)
    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    # 轻微自然色调变化
    bgr[:, :, 1] = np.clip(bgr[:, :, 1].astype(np.int16) + 8, 0, 255).astype(np.uint8)
    return bgr


def _crop_subpixel_roi(bgr, u_true, v_true, *, bright_shift=0.0, contrast=1.0, add_icons=False):
    side = 2 * QUERY_HALF + 1
    cu, cv_y = QUERY_HALF + 0.5, float(QUERY_HALF)
    M = np.array([[1.0, 0.0, u_true - cu], [0.0, 1.0, v_true - cv_y]], dtype=np.float32)
    patch = cv2.warpAffine(
        bgr, M, (side, side), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT
    )
    if contrast != 1.0 or bright_shift != 0.0:
        patch = np.clip(patch.astype(np.float32) * contrast + bright_shift, 0, 255).astype(np.uint8)
    if add_icons:
        # 模拟小地图上的亮白传送标、高饱和金色任务标与红色奇波标
        cv2.circle(patch, (int(cu + 42), int(cv_y - 24)), 8, (255, 255, 255), -1)
        cv2.circle(patch, (int(cu - 46), int(cv_y + 28)), 9, (10, 220, 255), -1)
        cv2.circle(patch, (int(cu + 22), int(cv_y + 46)), 7, (20, 30, 250), -1)
    return MinimapRoi(image=patch, center=(cu, cv_y), scale=1.0)


class V76LocalizationTests(unittest.TestCase):
    def setUp(self):
        self.terrain = _make_terrain(600, 600, seed=76)
        self.corridor = CorridorImage(self.terrain, scale=2.0, ox=0.0, oy=300.0)
        self.loc = SiftCorridorLocalizer(self.corridor)

    def test_sift_phase_subpixel_refinement_accuracy(self):
        u_true, v_true = 291.35, 314.70
        roi = _crop_subpixel_roi(self.terrain, u_true, v_true, add_icons=True)
        prior = self.corridor.to_world(u_true + 4.0, v_true - 3.5)
        fix = self.loc.locate_roi(roi, 1.0, prior=prior, search_radius=25.0)
        self.assertTrue(fix.accepted, f"Expected accepted fix, got reason={fix.reason}")
        u_est, v_est = self.corridor.to_pixel(*fix.position)
        err_px = math.hypot(u_est - u_true, v_est - v_true)
        self.assertLess(err_px, 0.35, f"Locate error too high: {err_px:.3f}px")

        # 模拟半透明 3D 背景透出 + SIFT 粗定位偏移 2.1px 时，相位相关精配应将其拉回 <0.35px
        h, w = roi.image.shape[:2]
        bg = np.zeros((h, w, 3), dtype=np.float32)
        bg[:, :, 0] = np.linspace(180, 60, h)[:, None]
        bg[:, :, 1] = np.linspace(150, 110, h)[:, None]
        bg[:, :, 2] = np.linspace(120, 70, h)[:, None]
        blended = np.clip(0.72 * roi.image.astype(np.float32) + 0.28 * bg, 0, 255).astype(np.uint8)
        roi_blend = MinimapRoi(image=blended, center=roi.center, scale=1.0)
        u_ref, v_ref, ok = self.loc._refine_subpixel_phase(roi_blend, self.loc._gray(blended), u_true + 1.8, v_true - 1.1)
        self.assertTrue(ok, "Phase refinement should succeed under semi-transparent background")
        self.assertLess(math.hypot(u_ref - u_true, v_ref - v_true), 0.35)

    def test_dense_dog_fallback_handles_night_and_icons(self):
        # 构造低对比度雾夜 + 强 UI 图标遮挡，强制走 _local_patch_fallback
        u_true, v_true = 260.4, 285.6
        roi = _crop_subpixel_roi(self.terrain, u_true, v_true, bright_shift=-35.0, contrast=0.55, add_icons=True)
        roi_gray = self.loc._gray(roi.image)
        prior = self.corridor.to_world(u_true - 6.0, v_true + 5.0)
        fb = self.loc._local_patch_fallback(roi, roi_gray, self.loc._mask, 2.0, 0.0, prior, 20.0)
        self.assertIsNotNone(fb, "Dense DoG fallback should succeed under night + HUD icon occlusion")
        self.assertEqual(fb.backend, "dense_dog_pyramid")
        u_est, v_est = self.corridor.to_pixel(*fb.position)
        err_px = math.hypot(u_est - u_true, v_est - v_true)
        self.assertLess(err_px, 0.75, f"Fallback error too high: {err_px:.3f}px")

    def test_dense_fallback_rejects_unmatched_flat_or_wrong_terrain(self):
        # 用完全不相关的噪声图测试：象限一致性必须拒绝误锁
        rng = np.random.default_rng(999)
        fake = rng.integers(60, 140, (2 * QUERY_HALF + 1, 2 * QUERY_HALF + 1, 3), dtype=np.uint8)
        roi = MinimapRoi(image=fake, center=(QUERY_HALF + 0.5, float(QUERY_HALF)), scale=1.0)
        prior = self.corridor.to_world(300.0, 300.0)
        fb = self.loc._local_patch_fallback(roi, self.loc._gray(fake), self.loc._mask, 3.0, 0.0, prior, 20.0)
        self.assertIsNone(fb, "Unrelated noise must not false-lock")

    def test_odometry_adaptive_keyframe_age_across_speeds(self):
        vo = MinimapOdometry(px_per_unit=1.0)
        slow_age = vo._adaptive_target_age((3.0, 0.0))      # 地面慢走
        mount_age = vo._adaptive_target_age((18.0, 0.0))    # 骑坐骑
        fly_age = vo._adaptive_target_age((50.0, 0.0))      # 高速飞行
        self.assertGreater(slow_age, mount_age)
        self.assertGreater(mount_age, fly_age)
        self.assertGreaterEqual(fly_age, vo.key_age[0])
        self.assertLessEqual(slow_age, vo.key_age[1])

    def test_pure_pursuit_ground_lookahead_and_stanley_convergence(self):
        cfg = GuidanceConfig()
        # 地面慢走 (3.5 m/s) 前瞻应自动收窄至 ~2-3.5m，远小于高速飞行的 6-18m
        L_walk = lookahead(cfg, 3.5 * cfg.units, precision_mode=True) / cfg.units
        L_fly = lookahead(cfg, 12.0 * cfg.units, precision_mode=False) / cfg.units
        self.assertLessEqual(L_walk, 3.5)
        self.assertGreaterEqual(L_walk, 2.0)
        self.assertGreater(L_fly, 10.0)

        # 闭环仿真：骑坐骑 (8 m/s) 从偏离中线 4m 处切回 60m 直线，稳态横向误差应收敛到 <0.25m 且无振荡
        a = (0.0, 0.0)
        b = (60.0 * cfg.units, 0.0)
        px, py = 0.0, 4.0 * cfg.units
        heading = 0.0
        speed = 8.0 * cfg.units
        dt = 0.05
        max_turn = 110.0 * dt
        for _ in range(120):
            desired = pursuit_course(cfg, (px, py), a, b, speed, precision_mode=True)
            diff = max(-max_turn, min(max_turn, angle_diff(desired, heading)))
            heading = (heading + diff) % 360.0
            rad = math.radians(heading)
            px += speed * math.cos(rad) * dt
            py += speed * math.sin(rad) * dt
            if px >= 55.0 * cfg.units:
                break
        final_xte_m = cross_track((px, py), a, b) / cfg.units
        self.assertLess(final_xte_m, 0.25, f"Steady-state XTE too large: {final_xte_m:.3f}m")

    def test_pure_pursuit_polyline_corner_blend(self):
        cfg = GuidanceConfig()
        a = (0.0, 0.0)
        b = (20.0 * cfg.units, 0.0)
        c = (40.0 * cfg.units, 12.0 * cfg.units)  # ~31° 平缓左弯
        p = (17.5 * cfg.units, 0.0)               # 距弯心 2.5m，开启平缓弯道衔接后应提前微微左偏
        course_blend = pursuit_course(cfg, p, a, b, 6.0 * cfg.units, next_point=c, allow_polyline_blend=True)
        course_stop = pursuit_course(cfg, p, a, b, 6.0 * cfg.units, next_point=c, allow_polyline_blend=False)
        self.assertGreater(angle_diff(course_blend, 0.0), 3.0)
        self.assertAlmostEqual(angle_diff(course_stop, 0.0), 0.0, places=2)

    def test_triangulate_huber_prunes_outlier_ray(self):
        # 真实目标在 (100m, 80m)，4 条正常方位线 + 1 条偏移 25° 的严重异常坏射线
        tx, ty = 100.0, 80.0
        origins = [(20.0, 20.0), (45.0, 10.0), (80.0, 15.0), (140.0, 25.0), (110.0, 20.0)]
        lines = []
        for idx, (ox, oy) in enumerate(origins):
            b = math.degrees(math.atan2(tx - ox, ty - oy)) % 360.0
            if idx == 2:
                b = (b + 25.0) % 360.0  # 注入 25° 离群坏射线
            lines.append({"origin": (ox, oy), "bearing": b, "pose_m": 3.0, "range_m": None, "frames": 1, "t": float(idx)})
        res = triangulate(lines)
        self.assertEqual(res["status"], "fixed", f"Expected fixed after outlier pruning, got {res}")
        self.assertGreaterEqual(res["dropped_outliers"], 1)
        err_m = math.hypot(res["position_m"][0] - tx, res["position_m"][1] - ty)
        self.assertLess(err_m, 1.5, f"Triangulated error too large: {err_m:.2f}m")

    def test_triangulate_fuses_interior_range_even_with_narrow_spread(self):
        # 仅 2 条方位线且张角 < 5°，但其中 1 条带可信图内测距 (30m)
        tx, ty = 60.0, 30.0
        o1, o2 = (60.0, 0.0), (62.0, 5.0)
        lines = [
            {"origin": o1, "bearing": math.degrees(math.atan2(tx - o1[0], ty - o1[1])) % 360.0,
             "pose_m": 3.0, "range_m": math.hypot(tx - o1[0], ty - o1[1]), "frames": 1, "t": 1.0},
            {"origin": o2, "bearing": math.degrees(math.atan2(tx - o2[0], ty - o2[1])) % 360.0,
             "pose_m": 3.0, "range_m": None, "frames": 1, "t": 2.0},
        ]
        res = triangulate(lines)
        self.assertEqual(res["status"], "fixed", f"Expected fixed with range fusion, got {res}")
        self.assertLess(math.hypot(res["position_m"][0] - tx, res["position_m"][1] - ty), 1.0)

    def test_multiframe_interior_anchor_fusion_rejects_outlier(self):
        samples = [
            {"t": 1.0, "position": [100.0, 200.0], "uncertainty_units": 12.0},
            {"t": 1.3, "position": [102.0, 198.0], "uncertainty_units": 10.0},
            {"t": 1.6, "position": [99.0, 201.0], "uncertainty_units": 11.0},
            {"t": 1.9, "position": [101.0, 200.5], "uncertainty_units": 9.0},
            {"t": 2.2, "position": [180.0, 290.0], "uncertainty_units": 12.0},  # 明显离群异常帧
        ]
        pos, unc = _fuse_interior_samples(samples)
        self.assertLess(math.hypot(pos[0] - 100.5, pos[1] - 199.9), 1.5)
        self.assertLess(unc, 9.0)

    def test_icon_cnn4_train_save_load_and_predict(self):
        import tempfile
        from pathlib import Path
        from src.perception.icon_cnn4 import CLASSES_4, IconCnn4Classifier, train_icon_cnn4

        rng = np.random.default_rng(76)
        xs, ys = [], []
        for cls_id in range(len(CLASSES_4)):
            for _ in range(60):
                bg = rng.uniform(0.15, 0.35, (3, 32, 32)).astype(np.float32)
                if cls_id == 0:  # egg: bright oval in center
                    bg[0, 10:22, 12:20] = 0.92
                    bg[1, 10:22, 12:20] = 0.85
                    bg[2, 10:22, 12:20] = 0.55
                elif cls_id == 1:  # special_kibo: magenta/gold star-like center
                    bg[0, 9:23, 9:23] = 0.95
                    bg[1, 12:20, 12:20] = 0.25
                    bg[2, 9:23, 9:23] = 0.90
                elif cls_id == 2:  # other_icon: cyan ring/frame
                    bg[1, 6:26, 6:10] = 0.90
                    bg[2, 6:26, 22:26] = 0.90
                # cls_id == 3: background only
                xs.append(bg)
                ys.append(cls_id)

        x_arr = np.stack(xs, axis=0)
        y_arr = np.array(ys, dtype=np.int64)
        clf, metrics = train_icon_cnn4(x_arr, y_arr, epochs=15, batch_size=32, lr=5e-3, seed=76)
        self.assertGreaterEqual(metrics["val_accuracy"], 0.90, f"Low val_accuracy: {metrics}")

        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "icon_cnn4.npz"
            clf.save(model_path)
            loaded = IconCnn4Classifier.load(model_path)
            p1 = clf.predict_batch(x_arr[:8])
            p2 = loaded.predict_batch(x_arr[:8])
            for a, b in zip(p1, p2):
                self.assertEqual(a.label, b.label)
                self.assertAlmostEqual(a.confidence, b.confidence, places=5)

    def test_arrow_cnn_train_save_load_and_angle_convergence(self):
        import tempfile
        from pathlib import Path
        from src.perception.arrow_cnn import TinyArrowRegressor
        from tools.train_arrow_cnn import _default_arrow_sprite, _synthesize_batch, train_arrow_model

        sprite_bgr, sprite_alpha = _default_arrow_sprite(32)
        xs, ys = _synthesize_batch([], sprite_bgr, sprite_alpha, count=1200, seed=76)
        model, metrics = train_arrow_model(
            xs[150:], ys[150:], xs[:150], ys[:150], epochs=25, batch_size=32, lr=3e-3, seed=76
        )
        self.assertLess(metrics["val_mae_deg"], 25.0, f"Arrow CNN did not converge: {metrics}")

        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "arrow_cnn.npz"
            model.save(model_path)
            loaded = TinyArrowRegressor.load(model_path)
            a1, c1 = model.predict_angles(xs[:8])
            a2, c2 = loaded.predict_angles(xs[:8])
            self.assertTrue(np.allclose(a1, a2, atol=1e-4))
            self.assertTrue(np.allclose(c1, c2, atol=1e-4))


if __name__ == "__main__":
    unittest.main()
