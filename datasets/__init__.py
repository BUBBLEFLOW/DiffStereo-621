import math

import torch
from torch.utils.data import Subset


def _maybe_subset(dataset, cfg):
    fraction = cfg.get("subset_fraction")
    max_samples = cfg.get("max_samples")
    if fraction is None and max_samples is None:
        return dataset

    dataset_len = len(dataset)
    if dataset_len == 0:
        return dataset

    if fraction is not None:
        if fraction <= 0 or fraction > 1:
            raise ValueError("subset_fraction must be in (0, 1].")
        subset_len = max(1, int(math.ceil(dataset_len * fraction)))
    else:
        subset_len = dataset_len

    if max_samples is not None:
        if max_samples <= 0:
            raise ValueError("max_samples must be positive.")
        subset_len = min(subset_len, int(max_samples))

    if subset_len >= dataset_len:
        return dataset

    seed = cfg.get("subset_seed", 0)
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(dataset_len, generator=generator)[:subset_len].tolist()
    return Subset(dataset, indices)


def get_dataset(cfg: dict):

    if cfg["name"] == "GTZAN":

        from audidata.datasets import GTZAN
        from audidata.io.crops import RandomCrop

        train_dataset = GTZAN(
            root=cfg["root"],
            split="train",
            test_fold=0,
            sr=cfg["sample_rate"],
            crop=RandomCrop(clip_duration=cfg["clip_duration"])
        )

    elif cfg["name"] == "Shutterstock":

        from audidata.datasets import Shutterstock
        from audidata.io.crops import RandomCrop

        train_dataset = Shutterstock(
            root=cfg["root"],
            sr=cfg["sample_rate"],
            crop=RandomCrop(clip_duration=cfg["clip_duration"])
        )

    elif cfg["name"] == "MUSDB18HQ":

        from audidata.datasets import MUSDB18HQ
        from audidata.io.crops import RandomCrop
    
        train_dataset = MUSDB18HQ(
            root=cfg["root"],
            split="train",
            sr=cfg["sample_rate"],
            crop=RandomCrop(clip_duration=cfg["clip_duration"])    
        ) #remix={"no_remix": 1.0, "half_remix": 0.0, "full_remix": 0.}

    elif cfg["name"] == "MAESTRO":

        from audidata.datasets import MAESTRO
        from audidata.io.crops import RandomCrop
        from audidata.transforms.midi import PianoRoll

        train_dataset = MAESTRO(
            root=cfg["root"],
            split="train",
            sr=cfg["sample_rate"],
            crop=RandomCrop(clip_duration=cfg["clip_duration"], end_pad=0.),
            target_transform=PianoRoll(fps=cfg["fps"], pitches_num=128),
        )

    elif cfg["name"] == "StereoFOA":

        from .stereo_foa import StereoFOADataset

        train_dataset = StereoFOADataset(
            root=cfg["root"],
            split=cfg.get("split"),
            sample_rate=cfg["sample_rate"],
            clip_duration=cfg.get("clip_duration"),
            random_crop=cfg.get("random_crop", True),
        )

    else:
        raise NotImplementedError(cfg["name"])

    return _maybe_subset(train_dataset, cfg)
