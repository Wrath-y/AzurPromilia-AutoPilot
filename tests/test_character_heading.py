"""角色箭头的有标签几何回归；模板自检不冒充实机准确率。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.image.character_heading import CharacterHeadingReader,SilhouetteHeading
from src.image.detection_assets import read_image
from src.image.minimap_locator import minimap_frame

ROOT=Path(__file__).resolve().parents[1]


def reference():
    return read_image(ROOT/'assets/map/minimap_arrow_south.png',cv2.IMREAD_UNCHANGED)


def embed(ref,size=65):
    crop=np.zeros((size,size,3),np.uint8)
    h,w=ref.shape[:2]
    region=crop[size//2-h//2:size//2-h//2+h,size//2-w//2:size//2-w//2+w]
    mask=ref[:,:,3]>0
    region[mask]=ref[:,:,:3][mask]
    return crop


class SilhouetteTests(unittest.TestCase):
    def test_real_labeled_foreground_has_expected_four_cardinal_directions(self):
        ref=reference();matcher=SilhouetteHeading(ref)
        for turns,heading in ((0,270.),(1,0.),(2,90.),(3,180.)):
            with self.subTest(heading=heading):
                result=matcher.match(embed(np.rot90(ref,turns).copy()))
                self.assertIsNotNone(result.heading)
                self.assertLessEqual(abs((result.heading-heading+180)%360-180),5.)
                self.assertGreater(result.score,.95)

    def test_interpolated_rotations_do_not_flip_the_arrow_tip(self):
        from src.image.arrow_heading import _rotate_template
        ref=reference();matcher=SilhouetteHeading(ref)
        for angle in (25.,55.,115.,155.,215.,295.):
            with self.subTest(angle=angle):
                color,alpha=_rotate_template(ref[:,:,:3].astype(np.float32),ref[:,:,3]/255.,angle,1.)
                rotated=np.dstack((color.clip(0,255).astype(np.uint8),(alpha*255).clip(0,255).astype(np.uint8)))
                result=matcher.match(embed(rotated))
                self.assertIsNotNone(result.heading)
                self.assertLessEqual(abs((result.heading-(270.+angle)+180)%360-180),10.)

    def test_blank_or_solid_terrain_has_no_heading(self):
        matcher=SilhouetteHeading(reference())
        for frame in (np.zeros((65,65,3),np.uint8),np.full((65,65,3),(30,200,240),np.uint8)):
            self.assertIsNone(matcher.match(frame).heading)

    def test_symmetric_foreground_is_rejected_as_ambiguous(self):
        ref=reference();frame=embed(ref)
        mirror=embed(np.rot90(ref,2).copy())
        frame=np.maximum(frame,mirror)
        self.assertIsNone(SilhouetteHeading(ref).match(frame).heading)

    def test_offcenter_arrow_cannot_be_selected_from_nearby_landmark(self):
        frame=embed(reference())
        shifted=np.roll(frame,15,axis=1)
        self.assertIsNone(SilhouetteHeading(reference()).match(shifted).heading)

    def test_invalid_foreground_and_frame_fail_closed(self):
        with self.assertRaises(ValueError):SilhouetteHeading(np.zeros((10,10,4),np.uint8))
        matcher=SilhouetteHeading(reference())
        self.assertIsNone(matcher.match(None).heading)
        self.assertIsNone(matcher.match(np.zeros((65,65),np.uint8)).heading)
        self.assertIsNone(matcher.match(np.zeros((65,65,3),np.float32)).heading)


class ReaderScopeTests(unittest.TestCase):
    def test_minimap_reads_only_world_radar_center(self):
        frame=np.zeros((1080,1920,3),np.uint8)
        geom=minimap_frame(1920,1080);x,y=geom.center_px
        frame[y-32:y+33,x-32:x+33]=embed(reference())
        reader=CharacterHeadingReader(ROOT)
        result=reader.read(frame,source='minimap_arrow')
        self.assertEqual(result.heading,270.)
        self.assertEqual(result.source,'minimap_arrow')
        self.assertIsNone(reader.read(frame,source='bigmap_arrow').heading)

    def test_missing_data_root_assets_do_not_fall_back_to_project_assets(self):
        with TemporaryDirectory() as directory:
            reader=CharacterHeadingReader(directory)
            frame=np.zeros((1080,1920,3),np.uint8)
            x,y=minimap_frame(1920,1080).center_px
            frame[y-32:y+33,x-32:x+33]=embed(reference())
            self.assertIsNone(reader.read(frame,source='minimap_arrow').heading)

    def test_unicode_data_root_is_read_only_and_not_replaced(self):
        with TemporaryDirectory(prefix='角色素材-') as directory:
            root=Path(directory);target=root/'assets/map';target.mkdir(parents=True)
            data=(ROOT/'assets/map/minimap_arrow_south.png').read_bytes()
            (target/'minimap_arrow_south.png').write_bytes(data)
            reader=CharacterHeadingReader(root)
            self.assertIsNotNone(reader.minimap)
            self.assertEqual((target/'minimap_arrow_south.png').read_bytes(),data)
            self.assertEqual(list(target.iterdir()),[target/'minimap_arrow_south.png'])

    def test_bigmap_uses_same_verified_center_and_private_mask(self):
        reader=CharacterHeadingReader(ROOT)
        fake=type('Result',(),{'accepted':False,'heading_accepted':False,'reason':'测试拒绝','candidates':[]})()
        with patch('src.image.bigmap_marker.find_bigmap_marker',return_value=fake) as match:
            result=reader.read(np.zeros((1080,1920,3),np.uint8),source='bigmap_arrow',center=(958.5,536.))
        self.assertIsNone(result.heading)
        kwargs=match.call_args.kwargs
        self.assertEqual(Path(kwargs['mask_path']),ROOT/'assets/map/bigmap_arrow_south_mask.png')
        self.assertEqual(kwargs['_position_gate'],(48,48,2.5))
        self.assertEqual(match.call_args.args[0].shape,(97,97,3))

    def test_small_or_clipped_frame_never_guesses_heading(self):
        reader=CharacterHeadingReader(ROOT)
        for frame in (None,np.zeros((5,5,3),np.uint8)):
            self.assertIsNone(reader.read(frame,source='minimap_arrow').heading)
        self.assertIsNone(reader.read(np.zeros((1080,1920,3),np.uint8),source='bigmap_arrow',center=(2,2)).heading)


class YellowBackgroundTests(unittest.TestCase):
    def fixture(self,name):
        with TemporaryDirectory(prefix='箭头黄底-') as directory:
            source=ROOT/'tests/fixtures/character_heading'/(name+'.png')
            target=Path(directory)/'crop.png'
            target.write_bytes(source.read_bytes())
            return read_image(target,cv2.IMREAD_COLOR)

    def test_saved_yellow_field_and_green_land_have_labeled_heading(self):
        matcher=SilhouetteHeading(reference())
        for name,expected in [('201_yellow_130',130.),('207_green_110',110.)]:
            with self.subTest(name=name):
                result=matcher.match(self.fixture(name))
                self.assertIsNotNone(result.heading)
                self.assertLessEqual(abs((result.heading-expected+180)%360-180),15.)
                self.assertEqual(result.method,'dual_highlight_silhouette')
                self.assertGreaterEqual(result.score,.78)
                self.assertGreaterEqual(result.direction_margin,.025)

    def test_yellow_land_without_arrow_is_rejected(self):
        result=SilhouetteHeading(reference()).match(self.fixture('201_yellow_removed'))
        self.assertIsNone(result.heading)

    def test_bright_yellow_terrain_shapes_cannot_be_forced_through(self):
        matcher=SilhouetteHeading(reference())
        for shape in ('square','circle','triangle','wheat'):
            frame=np.full((65,65,3),(66,168,205),np.uint8)
            color=(40,235,255)
            if shape=='square':cv2.rectangle(frame,(24,24),(40,40),color,-1)
            elif shape=='circle':cv2.circle(frame,(32,32),10,color,-1)
            elif shape=='triangle':cv2.fillConvexPoly(frame,np.array([[32,22],[23,39],[41,39]],np.int32),color)
            else:
                for x in (20,26,32,38,44):cv2.line(frame,(x,23),(x+3,42),color,2)
            with self.subTest(shape=shape):self.assertIsNone(matcher.match(frame).heading)

    def test_white_or_blue_landmark_at_center_is_not_yellow_role_arrow(self):
        matcher=SilhouetteHeading(reference())
        for color in [(255,230,120),(250,250,250)]:
            frame=np.full((65,65,3),(66,168,205),np.uint8)
            cv2.fillConvexPoly(frame,np.array([[32,22],[23,39],[41,39]],np.int32),color)
            self.assertIsNone(matcher.match(frame).heading)

    def test_small_brightness_change_does_not_reverse_saved_arrow(self):
        matcher=SilhouetteHeading(reference())
        crop=self.fixture('201_yellow_130')
        for delta in (-5,0,5):
            altered=np.clip(crop.astype(np.int16)+delta,0,255).astype(np.uint8)
            result=matcher.match(altered)
            if result.heading is not None:
                self.assertLessEqual(abs((result.heading-130.+180)%360-180),15.)
            else:
                self.assertTrue(result.reason)

    def test_severe_occlusion_has_no_guessed_angle(self):
        crop=self.fixture('201_yellow_130');crop[20:46,20:46]=(66,168,205)
        self.assertIsNone(SilhouetteHeading(reference()).match(crop).heading)

    def test_two_directions_superimposed_are_ambiguous_on_yellow_background(self):
        ref=reference();one=embed(ref);two=embed(np.rot90(ref,2).copy())
        frame=np.full((65,65,3),(66,168,205),np.uint8)
        hit=(one.sum(axis=2)>0)|(two.sum(axis=2)>0)
        frame[hit]=np.maximum(one,two)[hit]
        self.assertIsNone(SilhouetteHeading(ref).match(frame).heading)


class ScaleAndValidationTests(unittest.TestCase):
    def test_saved_labeled_crop_scale_normalization_preserves_direction(self):
        reader=CharacterHeadingReader(ROOT)
        with TemporaryDirectory(prefix='角色尺度-') as directory:
            target=Path(directory)/'crop.png'
            target.write_bytes((ROOT/'tests/fixtures/character_heading/201_yellow_130.png').read_bytes())
            source=read_image(target,cv2.IMREAD_COLOR)
        for height,width in [(720,1280),(1080,1920),(1440,2560)]:
            with self.subTest(height=height):
                frame=np.zeros((height,width,3),np.uint8)
                x,y=minimap_frame(width,height).center_px
                radius=max(12,round(32*height/1080.))
                patch=cv2.resize(source,(2*radius+1,2*radius+1),interpolation=cv2.INTER_LINEAR)
                frame[y-radius:y+radius+1,x-radius:x+radius+1]=patch
                result=reader.read(frame,source='minimap_arrow')
                self.assertIsNotNone(result.heading)
                self.assertLessEqual(abs((result.heading-130.+180)%360-180),15.)

    def test_twice_resampled_sparse_template_is_rejected_not_forced(self):
        reader=CharacterHeadingReader(ROOT)
        for height,width in [(720,1280),(1440,2560)]:
            frame=np.zeros((height,width,3),np.uint8)
            x,y=minimap_frame(width,height).center_px
            radius=max(12,round(32*height/1080.))
            patch=cv2.resize(embed(reference()),(2*radius+1,2*radius+1),interpolation=cv2.INTER_LINEAR)
            frame[y-radius:y+radius+1,x-radius:x+radius+1]=patch
            self.assertIsNone(reader.read(frame,source='minimap_arrow').heading)

    def test_invalid_label_or_acceptance_threshold_is_rejected(self):
        for kwargs in [dict(source_heading=float('nan')),dict(source_heading=True),
                       dict(min_score=-.1),dict(min_margin=2.)]:
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                SilhouetteHeading(reference(),**kwargs)
        with self.assertRaises(ValueError):
            SilhouetteHeading(reference()).match(embed(reference()),center_tolerance=100.)


if __name__=='__main__':unittest.main()
