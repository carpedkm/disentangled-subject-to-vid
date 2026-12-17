"""
Collate functions for batch processing in training.
"""
import torch
from PIL import Image


def _collate_prompts(items):
    first = items[0]
    if isinstance(first, dict) and 'prompt_emb' in first:
        return torch.cat([item['prompt_emb'] for item in items], dim=0)
    return items

def collate_fn(batch):
    """Collate function for custom batch sampler (unwraps nested batch structure)."""
    try:
        batch = batch[0]
        return {
            'reference_image': [item['reference_image'] for item in batch],
            'video': [item['video'] for item in batch],
            'prompt': _collate_prompts([item['prompt'] for item in batch]),
        }
    except Exception as e:
        print(f"Error in collate_fn: {e}")
        return None

def collate_fn_for_hard_switch(batch):
    """Collate function for custom batch sampler (unwraps nested batch structure)."""
    try:
        # batch = batch[0]
        return {
            'reference_image': [item['reference_image'] for item in batch],
            'video': [item['video'] for item in batch],
            'prompt': _collate_prompts([item['prompt'] for item in batch]),
        }
    except Exception as e:
        print(f"Error in collate_fn: {e}")
        return None


def collate_fn_wo_switch(batch):
    """Collate function for standard batch processing (no unwrapping)."""
    image0 = [item['reference_image'] for item in batch]
    image1 = [item['video'] for item in batch]

    # Handle both image and video prompts
    if isinstance(image1[0], Image.Image):
        prompt1 = _collate_prompts([item['prompt'] for item in batch])
    else:
        prompt1 = [item['prompt'] for item in batch]

    return {'reference_image': image0, 'video': image1, 'prompt': prompt1}
