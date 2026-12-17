"""
Synchronized Batch samplers for distributed training with consistent batch type across GPUs.
"""
import torch
import torch.distributed as dist
import random
import numpy as np


class SyncCustomBatchSampler(torch.utils.data.Sampler):
    """
    Synchronized batch sampler that ensures all GPUs alternate between video
    and image batches in the same manner during distributed training.

    Key differences from CustomBatchSampler:
    - Uses a deterministic approach based on iteration count for batch type selection
    - Optionally can use rank 0 to broadcast the decision (if use_broadcast=True)
    - Ensures consistent random seed across ranks for shuffling
    """

    def __init__(self, video_id_len, image_id_len, batch_size, video_batch_size,
                 p=0.5, prev_batch_sampler_4000=False, seed=42, use_broadcast=False):
        """
        Args:
            video_id_len: Number of video samples
            image_id_len: Number of image samples
            batch_size: Batch size for images
            video_batch_size: Batch size for videos
            p: Probability of selecting video batch (0.5 = equal probability)
            prev_batch_sampler_4000: Debug flag for compatibility
            seed: Random seed for consistent shuffling across GPUs
            use_broadcast: If True, use rank 0 to broadcast decision (requires dist.is_initialized())
        """
        # Use consistent seed across all ranks for initial shuffling
        self.rng = np.random.RandomState(seed)

        # Setup and shuffle IDs with consistent random state
        self.image_ids = list(range(image_id_len))
        self.rng.shuffle(self.image_ids)
        self.video_ids = [idx_ + image_id_len for idx_ in range(video_id_len)]
        self.rng.shuffle(self.video_ids)

        self.batch_size = batch_size
        self.p = p
        self.video_flag, self.image_flag = 0, 0
        self.video_batch_size = video_batch_size
        self.image_batch_size = batch_size
        self.prev_batch_sampler_4000 = prev_batch_sampler_4000
        self.use_broadcast = use_broadcast
        self.seed = seed

        # Counter for deterministic batch type selection
        self.iteration_counter = 0

        # Initialize random generator for batch type selection
        self.batch_type_rng = np.random.RandomState(seed)

        # Pre-generate a sequence of batch type decisions for deterministic behavior
        # Generate enough for a very long training run
        self.batch_type_sequence_length = 100000
        self.batch_type_sequence = self.batch_type_rng.random(self.batch_type_sequence_length) < p

    def __iter__(self):
        if len(self.image_ids) <= self.image_batch_size or len(self.video_ids) <= self.video_batch_size:
            raise ValueError("Provide more image pairs and videos than their respective batch sizes.")
        for _ in range(len(self)):
            # Determine batch type using pre-generated sequence
            # This ensures all GPUs use the same decision for each iteration
            batch_idx = self.iteration_counter % self.batch_type_sequence_length
            is_video_batch = self.batch_type_sequence[batch_idx]

            # Alternative: Use broadcast from rank 0 (requires distributed initialization)
            if self.use_broadcast and dist.is_initialized():
                if dist.get_rank() == 0:
                    # Rank 0 decides
                    is_video_batch = torch.tensor([1 if random.random() < self.p else 0], dtype=torch.int)
                else:
                    is_video_batch = torch.tensor([0], dtype=torch.int)

                # Broadcast decision to all ranks
                dist.broadcast(is_video_batch, src=0)
                is_video_batch = bool(is_video_batch.item())

            self.iteration_counter += 1

            if is_video_batch:
                # Sample from video dataset
                video_batch = self.video_ids[self.video_flag:self.video_flag + self.video_batch_size]
                self.video_flag = (self.video_flag + self.video_batch_size) % (len(self.video_ids) - self.video_batch_size)
                yield video_batch
            else:
                # Sample from image dataset
                image_batch = self.image_ids[self.image_flag:self.image_flag + self.image_batch_size]
                if self.prev_batch_sampler_4000 is True:  # for DEBUG
                    self.image_flag = (self.image_flag + self.image_batch_size) % (len(self.video_ids) - self.image_batch_size)
                else:
                    self.image_flag = (self.image_flag + self.image_batch_size) % (len(self.image_ids) - self.image_batch_size)
                yield image_batch

    def __len__(self):
        return len(self.video_ids) + len(self.image_ids)

    def set_epoch(self, epoch):
        """
        Set epoch for reproducibility. Call this at the beginning of each epoch
        to ensure consistent behavior across epochs while maintaining randomness.
        """
        # Regenerate the batch type sequence with a new seed based on epoch
        self.batch_type_rng = np.random.RandomState(self.seed + epoch)
        self.batch_type_sequence = self.batch_type_rng.random(self.batch_type_sequence_length) < self.p
        self.iteration_counter = 0


class DeterministicCustomBatchSampler(torch.utils.data.Sampler):
    """
    Fully deterministic version that uses a pattern-based approach for batch type selection.
    This guarantees exact proportion of video vs image batches.
    """

    def __init__(self, video_id_len, image_id_len, batch_size, video_batch_size,
                 p=0.5, prev_batch_sampler_4000=False, seed=42):
        """
        Args:
            video_id_len: Number of video samples
            image_id_len: Number of image samples
            batch_size: Batch size for images
            video_batch_size: Batch size for videos
            p: Proportion of video batches (e.g., 0.5 means 50% video, 50% image)
            prev_batch_sampler_4000: Debug flag for compatibility
            seed: Random seed for consistent shuffling
        """
        self.seed = seed
        self.rng = np.random.RandomState(seed)

        # Setup and shuffle IDs
        self.image_ids = list(range(image_id_len))
        self.rng.shuffle(self.image_ids)
        self.video_ids = [idx_ + image_id_len for idx_ in range(video_id_len)]
        self.rng.shuffle(self.video_ids)

        self.batch_size = batch_size
        self.p = p
        self.video_flag, self.image_flag = 0, 0
        self.video_batch_size = video_batch_size
        self.image_batch_size = batch_size
        self.prev_batch_sampler_4000 = prev_batch_sampler_4000

        # Create deterministic pattern
        # For example, if p=0.5, pattern is [True, False, True, False, ...]
        # If p=0.3, pattern might be [True, False, False, True, False, False, False, ...]
        self.pattern_length = 10  # Use 10 as base for decimal probabilities
        num_video_in_pattern = int(self.pattern_length * p)
        self.batch_type_pattern = ([True] * num_video_in_pattern +
                                    [False] * (self.pattern_length - num_video_in_pattern))
        # Shuffle the pattern once for variety, but keep it fixed after
        self.rng.shuffle(self.batch_type_pattern)

        self.iteration_counter = 0

    def __iter__(self):
        if len(self.image_ids) <= self.image_batch_size or len(self.video_ids) <= self.video_batch_size:
            raise ValueError("Provide more image pairs and videos than their respective batch sizes.")
        for _ in range(len(self)):
            # Use pattern to determine batch type
            pattern_idx = self.iteration_counter % self.pattern_length
            is_video_batch = self.batch_type_pattern[pattern_idx]
            self.iteration_counter += 1

            if is_video_batch:
                # Sample from video dataset
                video_batch = self.video_ids[self.video_flag:self.video_flag + self.video_batch_size]
                self.video_flag = (self.video_flag + self.video_batch_size) % (len(self.video_ids) - self.video_batch_size)
                yield video_batch
            else:
                # Sample from image dataset
                image_batch = self.image_ids[self.image_flag:self.image_flag + self.image_batch_size]
                if self.prev_batch_sampler_4000 is True:  # for DEBUG
                    self.image_flag = (self.image_flag + self.image_batch_size) % (len(self.video_ids) - self.image_batch_size)
                else:
                    self.image_flag = (self.image_flag + self.image_batch_size) % (len(self.image_ids) - self.image_batch_size)
                yield image_batch

    def __len__(self):
        return len(self.video_ids) + len(self.image_ids)

    def set_epoch(self, epoch):
        """
        Set epoch for shuffling data order while maintaining deterministic batch type pattern.
        """
        # Re-shuffle the data indices with epoch-based seed
        self.rng = np.random.RandomState(self.seed + epoch)
        self.image_ids = list(range(len(self.image_ids)))
        self.rng.shuffle(self.image_ids)
        self.video_ids = [idx_ + len(self.image_ids) for idx_ in range(len(self.video_ids))]
        self.rng.shuffle(self.video_ids)
        # Reset counters
        self.video_flag, self.image_flag = 0, 0
