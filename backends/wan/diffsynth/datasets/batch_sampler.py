"""
Batch samplers for custom dataset loading with stochastic support.
"""
import torch
import random


class CustomBatchSampler(torch.utils.data.Sampler):
    """Batch sampler that alternates between video and image batches with probability p."""

    def __init__(self, video_id_len, image_id_len, batch_size, video_batch_size, p=0.5, prev_batch_sampler_4000=False):
        # Setup and shuffle IDs
        self.image_ids = list(range(image_id_len))
        random.shuffle(self.image_ids)
        self.video_ids = [idx_ + image_id_len for idx_ in range(video_id_len)]  # Offset to avoid overlap 0~999 image_id, 1000~1999 video_id 이런식이 되는거지 image_id_len이 1000이면..
        random.shuffle(self.video_ids)

        self.batch_size = batch_size
        self.p = p
        self.video_flag, self.image_flag = 0, 0
        self.video_batch_size = video_batch_size
        self.image_batch_size = batch_size
        self.prev_batch_sampler_4000 = prev_batch_sampler_4000

    def __iter__(self):
        if len(self.image_ids) <= self.image_batch_size or len(self.video_ids) <= self.video_batch_size:
            raise ValueError("Provide more image pairs and videos than their respective batch sizes.")
        for _ in range(len(self)):
            if random.random() < self.p:
                # Sample from video dataset
                video_batch = self.video_ids[self.video_flag:self.video_flag + self.video_batch_size]
                self.video_flag = (self.video_flag + self.video_batch_size) % (len(self.video_ids) - self.video_batch_size)
                yield video_batch
            else:
                # Sample from image dataset
                image_batch = self.image_ids[self.image_flag:self.image_flag + self.image_batch_size]
                if self.prev_batch_sampler_4000 is True: # for DEBUG
                    self.image_flag = (self.image_flag + self.image_batch_size) % (len(self.video_ids) - self.image_batch_size)
                else:
                    self.image_flag = (self.image_flag + self.image_batch_size) % (len(self.image_ids) - self.image_batch_size)
                yield image_batch

    def __len__(self):
        return len(self.video_ids) + len(self.image_ids)
