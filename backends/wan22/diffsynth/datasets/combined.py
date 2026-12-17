"""
Combined dataset for merging video and image datasets.
"""
import torch


class CombinedDataset(torch.utils.data.Dataset):
    """Combined dataset that merges video and image datasets."""

    def __init__(self, video_dataset, image_dataset, p=0.1):
        self.video_dataset = video_dataset
        self.image_dataset = image_dataset
        self.p = p  # Not used in getitem, but kept for compatibility

    def __len__(self):
        return len(self.video_dataset) + len(self.image_dataset)

    def __getitem__(self, idx):
        if isinstance(idx, list):
            return [self.__get_single_item(i) for i in idx]
        return self.__get_single_item(idx)

    def __get_single_item(self, idx):
        """Route index to appropriate dataset based on index value."""
        if idx >= len(self.image_dataset):
            return self.video_dataset[idx]
        return self.image_dataset[idx % len(self.image_dataset)]
