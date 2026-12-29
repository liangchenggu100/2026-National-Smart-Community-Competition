#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json
from pathlib import Path
import tempfile
import unittest

import detector as d
import cv2
import numpy as np
import torch


class DetectorChecks(unittest.TestCase):
    def test_letterbox_and_flip_use_same_geometry(self):
        image = np.full((100, 200, 3), [10, 20, 230], np.uint8)
        objects = [dict(label='normal', bbox=[20, 10, 80, 90])]
        tensor, target, mapping = d.prepare(image, objects, ['normal'], 320)
        self.assertEqual(tuple(tensor.shape), (1, 3, 320, 320))
        np.testing.assert_allclose(tensor[0, :, 160, 160], np.array([230, 20, 10])/255, atol=1e-7)
        np.testing.assert_allclose(mapping, [1.6, 1.6, 0, 80])
        np.testing.assert_allclose(target[0, 2:], [.25, .5, .3, .4])
        _, flipped, _ = d.prepare(image, objects, ['normal'], 320, variant=1)
        np.testing.assert_allclose(flipped[0, 2:], [.75, .5, .3, .4])

    def test_source_review_hash_and_box_guards(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            picture = root/'sample.png'
            cv2.imwrite(str(picture), np.zeros((80, 100, 3), np.uint8))
            item = dict(image=str(picture), sha256=d.sha(picture), width=100, height=80, reviewed=True,
                        objects=[dict(label='normal', bbox=[0, 0, 20, 60]), dict(label='normal', bbox=[40, 0, 70, 60])])
            dataset = dict(format='independent_detection_boxes_v1', task='check_task', labels=['normal'], images=[item])
            path = root/'annotation.json'
            def save():
                d.write_json(path, dataset)
            save()
            self.assertEqual(len(d.load_data(path)['images']), 1)
            item['reviewed'] = False
            save()
            with self.assertRaises(ValueError): d.load_data(path)
            item['reviewed'] = True
            item['objects'][0]['bbox'] = [-1, 0, 20, 60]
            save()
            with self.assertRaises(ValueError): d.load_data(path)
            item['objects'][0]['bbox'] = [0, 0, 20, 60]
            dataset['images'].append(item.copy())
            save()
            with self.assertRaises(ValueError): d.load_data(path)
            dataset['images'].pop()
            item['sha256'] = 'wrong'
            save()
            with self.assertRaises(ValueError): d.load_data(path)

    def test_nms_removes_conflicting_labels_and_preserves_small_nested_target(self):
        class Fixed:
            def __call__(self, tensor):
                return (torch.tensor([[[160., 160., 160., 160., .9, .9, 0],
                                       [160., 160., 160., 160., .8, .9, 0],
                                       [160., 160., 40., 40., .9, 0, .8]]]),)
        predictions = d.detect(Fixed(), np.zeros((100, 200, 3), np.uint8), ['bin', 'sticker'], 320)
        self.assertEqual([p['label'] for p in predictions], ['bin', 'sticker'])
        self.assertEqual(predictions[0]['bbox'], [50., 0., 150., 100.])

    def test_close_saved_two_fallen_instances_survive_nms(self):
        class Fixed:
            def __call__(self, tensor):
                # Coordinates from the user's close/overlapping 3-vehicle setup,
                # plus the 80px top letterbox padding for 640x480 -> 640 square.
                return (torch.tensor([[[324., 419.5, 80., 81., .95, .95, .01],
                                       [386.5, 443., 101., 58., .94, .01, .95],
                                       [480., 451., 134., 70., .93, .01, .95]]]),)
        predictions = d.detect(Fixed(), np.zeros((480, 640, 3), np.uint8), ['normal', 'fallen'], 640)
        self.assertEqual(sum(o['label'] == 'normal' for o in predictions), 1)
        self.assertEqual(sum(o['label'] == 'fallen' for o in predictions), 2)

    def test_training_head_gradient_does_not_change_backbone(self):
        torch.set_num_threads(2)
        model = d.build(['normal', 'fallen'])
        backbone = next(model.model[0].parameters())
        original = backbone.detach().clone()
        x, target, _ = d.prepare(np.zeros((100, 200, 3), np.uint8), [dict(label='normal', bbox=[20, 10, 80, 90])], ['normal', 'fallen'], 320)
        head = model.model[-1]
        feature = d.features(model, x)
        head.train()
        loss, _ = d.ComputeLoss(model)(head(feature), target)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertFalse(backbone.requires_grad)
        self.assertIsNone(backbone.grad)
        self.assertTrue(torch.equal(backbone, original))
        self.assertTrue(any(p.grad is not None and torch.count_nonzero(p.grad) > 0 for p in head.parameters()))

    def test_non_motor_vehicle_head_starts_from_bicycle_and_motorcycle(self):
        torch.set_num_threads(2)
        saved = d.load_legacy(d.BASE)
        source = (saved.get('ema') or saved['model']).float().eval().model[-1]
        model = d.build(['non_motor_vehicle'])
        target = model.model[-1]
        with torch.no_grad():
            source_w = source.m[0].weight.view(source.na, source.no, -1)
            source_b = source.m[0].bias.view(source.na, source.no)
            target_w = target.m[0].weight.view(target.na, target.no, -1)
            target_b = target.m[0].bias.view(target.na, target.no)
            torch.testing.assert_close(target_w[:, 5], source_w[:, [6, 8]].mean(1))
            torch.testing.assert_close(target_b[:, 5], source_b[:, [6, 8]].mean(1))

    def test_resume_restores_weights_and_rejects_incompatible_model(self):
        torch.set_num_threads(2)
        model = d.build(['normal', 'fallen'])
        head_weight = model.model[-1].m[0].weight
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with torch.no_grad(): head_weight.fill_(.123)
            torch.save(model.state_dict(), str(root/'weights.pt'))
            metadata = dict(status='complete', task='bike_state', labels=['normal','fallen'],
                            image_size=640, source_weights_sha256=d.sha(d.BASE), epochs=200)
            d.write_json(root/'model.json', metadata)
            with torch.no_grad(): head_weight.zero_()
            data = dict(task='bike_state', labels=['normal','fallen'])
            previous = d.restore_training_head(model,root,data,640)
            self.assertTrue(torch.allclose(head_weight, torch.full_like(head_weight,.123)))
            self.assertEqual(previous['previous_epochs'],200)
            self.assertFalse(next(model.model[0].parameters()).requires_grad)
            self.assertTrue(head_weight.requires_grad)
            for key, wrong in [('task','trash_lids'), ('labels',['fallen','normal']), ('status','training'),
                               ('image_size',416), ('source_weights_sha256','wrong')]:
                modified = dict(metadata); modified[key] = wrong
                d.write_json(root/'model.json', modified)
                with self.assertRaises(ValueError): d.restore_training_head(model,root,data,640)


if __name__ == '__main__':
    unittest.main(verbosity=2)
