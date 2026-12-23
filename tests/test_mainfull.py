import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml
from safetensors.torch import load_file

from epint import EpiNT
from epint.data.full_hdf5 import loaders, prepare_full_manifest
from epint.tasks.pretrain import Pretrain

ROOT = Path(__file__).resolve().parents[1]


def config(task):
    args = yaml.safe_load((ROOT / 'configs/default.yaml').read_text())
    args.update(yaml.safe_load((ROOT / f'configs/{task}_configs.yaml').read_text()))
    return Namespace(**args)


class Mainfull(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / 'test.hdf5'
        self.keys = self.root / 'test_vali_keys.txt'
        self.keys.write_text('heldout\n')
        with h5py.File(self.source, 'w') as f:
            for key, start, end in [('DS003029_a', 1, 4), ('TUEP_b', 4, 8),
                                    ('other', 8, 12), ('heldout', 12, 17)]:
                f[key] = np.repeat(np.arange(start, end, dtype='f')[:, None], 3072, axis=1)

    def test_coverage(self):
        manifest = prepare_full_manifest(self.source, self.keys, self.root)
        self.assertEqual(manifest['source_window_counts'], {'scalp': 4, 'ieeg': 3, 'other': 4})
        for workers in [0, 2]:
            train, val = loaders(manifest, 2, workers, 0)
            for epoch in range(2):
                rng = np.random.default_rng(np.random.SeedSequence([0, epoch]))
                order = rng.permutation(5)
                expected = np.arange(1, 11).reshape(5, 2)[order].ravel().tolist() + [11]
                self.assertEqual(torch.cat(list(train))[:, 0].tolist(), expected)
            self.assertEqual(torch.cat(list(val))[:, 0].tolist(), [12, 13, 14, 15])
        self.keys.write_text('missing\n')
        with self.assertRaises(ValueError):
            prepare_full_manifest(self.source, self.keys, self.root)

    def test_train(self):
        args = config('pretrain')
        vars(args).update(pretrain_dataset=str(self.source), RESULTS_DIR=str(self.root),
                          mixed_precision='no', max_epoch=2, train_batch_size=4,
                          num_workers=0, interval=2, d_model=32, num_heads=4,
                          dim_feedforward=64, num_layers=1)
        task = Pretrain(args)
        task.train()
        self.assertTrue(task.model.training)
        folder, = (task.results_dir / 'checkpoints').iterdir()
        report = json.loads((folder / 'budget_summary.json').read_text())
        self.assertEqual((report['actual_windows'], report['actual_batches'],
                          report['optimizer_updates']), (22, 6, 6))
        final = load_file(folder / 'model.safetensors')
        EpiNT(args).load_state_dict(final, strict=True)
        for key, value in task.model.state_dict().items():
            self.assertTrue(torch.equal(value.cpu(), final[key]))

    def test_release(self):
        model = EpiNT(config('finetune')).eval()
        def read(name):
            return torch.load(ROOT / 'weights' / name, map_location='cpu', weights_only=True)
        backbone = read('representations.bin')
        probe = read('finetune_on_MAYO.bin')
        self.assertEqual((len(backbone), len(probe)), (101, 103))
        missing, extra = model.load_state_dict(backbone, strict=False)
        self.assertEqual(set(missing), {'head.weight', 'head.bias'})
        self.assertFalse(extra)
        model.load_state_dict(probe, strict=True)
        self.assertTrue(all(torch.equal(v, probe[k]) for k, v in backbone.items()))
        with torch.no_grad():
            logits, cls = model(torch.randn(2, 3072))
        self.assertEqual(logits.shape, (2, 2))
        self.assertEqual(cls.shape, (2, 1, 512))
