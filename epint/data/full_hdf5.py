import hashlib
import json
import math
import os
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler, DataLoader

PREFIXES = {
    'scalp': ['TUEP', 'TUSZ', 'DS003555', 'Siena', 'JHCH_JHMCHH', 'Mendeley'],
    'ieeg': ['DS003029', 'DS003498', 'DS003844', 'DS003876', 'DS004100', 'DS005398'],
}
FULL_CONDITION = 'full-hdf5'
VERSION = 1


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    os.replace(tmp, path)


def inspect_source(source, vali_path):
    source = Path(source).resolve()
    stat = source.stat()
    validation = Path(vali_path).read_text().splitlines()
    if len(validation) != len(set(validation)):
        raise ValueError('Duplicate validation keys')
    validation_set = set(validation)
    pools = {m: [] for m in PREFIXES}
    excluded = []
    val_shapes = []
    with h5py.File(source, 'r') as h5:
        if not validation_set.issubset(h5.keys()):
            raise ValueError('Validation keys are missing from the HDF5 file')
        for key in sorted(h5.keys()):
            ds = h5[key]
            if not isinstance(ds, h5py.Dataset) or ds.ndim != 2 or ds.shape[1] != 3072:
                raise ValueError(f'Expected single-channel (N, 3072) dataset: {key}')
            entry = {'key': key, 'windows': int(ds.shape[0]), 'dtype': str(ds.dtype)}
            if key in validation_set:
                val_shapes.append(entry)
                continue
            matches = [m for m, prefixes in PREFIXES.items()
                       if any(key == p or key.startswith(p + '_') for p in prefixes)]
            if len(matches) > 1:
                raise ValueError(f'Ambiguous modality: {key}')
            (pools[matches[0]] if matches else excluded).append(entry)
    return {
        'source': str(source), 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns,
        'validation_path': str(Path(vali_path).resolve()),
        'validation_sha256': file_digest(vali_path), 'validation': val_shapes,
        'pools': pools, 'excluded_training_keys': excluded, 'prefixes': PREFIXES,
    }


def prepare_full_manifest(source, vali_path, root, seed=0, dry_run=False):
    """All non-validation windows; offsets are implicit, not stored as an array."""
    inventory = inspect_source(source, vali_path)
    pools = inventory['pools']
    counts = {m: sum(x['windows'] for x in pool) for m, pool in pools.items()}
    extra = inventory.pop('excluded_training_keys')
    counts['other'] = sum(x['windows'] for x in extra)
    pools['full'] = sorted([x for pool in pools.values() for x in pool] + extra,
                           key=lambda x: x['key'])
    inventory['additional_training_keys'] = extra
    budget = sum(counts.values())
    if budget <= 0:
        raise ValueError('Full training pool is empty')
    description = {'version': VERSION, 'condition': FULL_CONDITION,
                   'budget': budget, 'sample_seed': seed, 'inventory': inventory,
                   'source_window_counts': counts, 'index_policy': 'implicit_contiguous'}
    manifest = dict(description, identity=digest(description), indices={})
    path = Path(root) / 'manifest.json'
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError('Source/seed changed. Use a new --artifact_dir; existing manifest is immutable.')
    elif not dry_run:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, manifest)
    return manifest


class WindowBatches(Dataset):
    """Read one contiguous range across any number of sorted training keys."""
    def __init__(self, manifest):
        self.source = manifest['inventory']['source']
        pool = manifest['inventory']['pools']['full']
        self.keys = [item['key'] for item in pool]
        self.ends = np.cumsum([item['windows'] for item in pool], dtype=np.int64)
        self._h5 = None
        self._pid = None

    def __len__(self):
        return int(self.ends[-1])

    def __getstate__(self):
        return dict(self.__dict__, _h5=None, _pid=None)

    def __getitem__(self, bounds):
        if self._pid != os.getpid():
            self._h5 = h5py.File(self.source, 'r')
            self._pid = os.getpid()
        start, stop = bounds
        pieces = []
        while start < stop:
            i = int(np.searchsorted(self.ends, start, side='right'))
            offset = int(self.ends[i - 1]) if i else 0
            end = min(stop, int(self.ends[i]))
            values = self._h5[self.keys[i]][start - offset:end - offset]
            pieces.append(np.asarray(values, dtype=np.float32))
            start = end
        return torch.from_numpy(np.concatenate(pieces))


class BlockSampler(Sampler):
    """Shuffle complete blocks each epoch and keep the partial block last."""
    def __init__(self, windows, batch_size, seed):
        self.windows, self.batch_size, self.seed = windows, batch_size, seed
        self.epoch = 0

    def __len__(self):
        return math.ceil(self.windows / self.batch_size)

    def __iter__(self):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch]))
        self.epoch += 1
        count, tail = divmod(self.windows, self.batch_size)
        for i in rng.permutation(count):
            start = int(i) * self.batch_size
            yield start, start + self.batch_size
        if tail:
            yield count * self.batch_size, self.windows


def loaders(manifest, batch_size, workers, seed):
    from .make_datasets import OneSampleDataset

    train = DataLoader(WindowBatches(manifest), batch_size=None,
                       sampler=BlockSampler(manifest['budget'], batch_size, seed),
                       num_workers=workers, pin_memory=True,
                       generator=torch.Generator().manual_seed(seed))
    validation = OneSampleDataset(manifest['inventory']['source'], train=False)
    val = DataLoader(validation, batch_size=batch_size, num_workers=workers,
                     pin_memory=True, drop_last=True,
                     generator=torch.Generator().manual_seed(seed))
    if not len(val):
        raise ValueError('Validation requires at least one full batch')
    return train, val
