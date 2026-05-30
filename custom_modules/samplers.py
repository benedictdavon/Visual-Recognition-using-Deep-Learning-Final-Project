import math
from itertools import accumulate
from typing import Iterator, List, Sequence

import torch
from torch.utils.data import Sampler

from mmengine.dist import get_dist_info, sync_random_seed
from mmdet.registry import DATA_SAMPLERS


@DATA_SAMPLERS.register_module()
class SourceRatioConcatSampler(Sampler):
    """Sample a ConcatDataset with a fixed source ratio across iterations.

    ``GroupMultiSourceSampler`` needs a large enough batch to express ratios
    such as 3:5 inside each batch. On an 8GB GPU we often need batch_size=1, so
    this sampler expresses the ratio over consecutive iterations instead.
    """

    def __init__(self,
                 dataset,
                 source_ratio: Sequence[int],
                 shuffle: bool = True,
                 seed: int = None,
                 round_up: bool = True) -> None:
        if not hasattr(dataset, 'datasets'):
            raise TypeError('SourceRatioConcatSampler requires ConcatDataset.')
        if len(dataset.datasets) != len(source_ratio):
            raise ValueError(
                'source_ratio length must match number of datasets: '
                f'{len(source_ratio)} vs {len(dataset.datasets)}')
        if any(r <= 0 for r in source_ratio):
            raise ValueError(f'source_ratio must be positive: {source_ratio}')

        rank, world_size = get_dist_info()
        self.dataset = dataset
        self.source_ratio = [int(r) for r in source_ratio]
        self.shuffle = shuffle
        self.seed = sync_random_seed() if seed is None else int(seed)
        self.round_up = round_up
        self.rank = rank
        self.world_size = world_size
        self.epoch = 0

        self.source_lengths = [len(ds) for ds in dataset.datasets]
        self.source_offsets = [0] + list(accumulate(self.source_lengths))[:-1]
        self.source_pattern = [
            source_id
            for source_id, repeat in enumerate(self.source_ratio)
            for _ in range(repeat)
        ]
        cycles = max(
            math.ceil(length / ratio)
            for length, ratio in zip(self.source_lengths, self.source_ratio))
        self.total_size = cycles * sum(self.source_ratio)
        if self.round_up:
            self.num_samples = int(
                math.ceil(self.total_size / self.world_size))
            self.total_size = self.num_samples * self.world_size
        else:
            self.num_samples = int(
                math.ceil((self.total_size - self.rank) / self.world_size))

    def __iter__(self) -> Iterator[int]:
        source_indices = [
            self._new_source_indices(source_id, 0)
            for source_id in range(len(self.source_lengths))
        ]
        source_positions = [0 for _ in self.source_lengths]
        source_rollovers = [0 for _ in self.source_lengths]

        indices: List[int] = []
        for step in range(self.total_size):
            source_id = self.source_pattern[step % len(self.source_pattern)]
            if source_positions[source_id] >= len(source_indices[source_id]):
                source_rollovers[source_id] += 1
                source_indices[source_id] = self._new_source_indices(
                    source_id, source_rollovers[source_id])
                source_positions[source_id] = 0

            local_idx = source_indices[source_id][source_positions[source_id]]
            source_positions[source_id] += 1
            indices.append(self.source_offsets[source_id] + local_idx)

        indices = indices[self.rank:self.total_size:self.world_size]
        return iter(indices)

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _new_source_indices(self, source_id: int, rollover: int) -> List[int]:
        length = self.source_lengths[source_id]
        if not self.shuffle:
            return list(range(length))

        generator = torch.Generator()
        generator.manual_seed(
            self.seed + self.epoch * 1000003 + source_id * 1009 + rollover)
        return torch.randperm(length, generator=generator).tolist()
