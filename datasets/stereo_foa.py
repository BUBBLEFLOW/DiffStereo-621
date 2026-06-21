import math
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.utils.data import Dataset


def _resample_audio(audio, orig_sr, target_sr):
    if orig_sr == target_sr:
        return audio

    gcd = math.gcd(orig_sr, target_sr)
    up = target_sr // gcd
    down = orig_sr // gcd
    return resample_poly(audio, up, down, axis=1).astype(np.float32)


def _load_audio(path, sample_rate, expected_channels):
    audio, sr = sf.read(path, always_2d=True, dtype="float32")
    audio = audio.T

    if audio.shape[0] != expected_channels:
        raise RuntimeError(
            f"{path} has {audio.shape[0]} channels, expected {expected_channels}."
        )

    return _resample_audio(audio, sr, sample_rate)


def _crop_start(lengths, target_length, random_crop):
    if target_length is None or not random_crop:
        return 0

    max_start = min(
        max(0, length - target_length)
        for length in lengths
    )
    return random.randint(0, max_start) if max_start > 0 else 0


def _crop_or_pad(audio, target_length, start=0):
    if target_length is None:
        return audio

    length = audio.shape[1]
    if length > target_length:
        return audio[:, start:start + target_length]

    if length < target_length:
        pad_width = target_length - length
        return np.pad(audio, ((0, 0), (0, pad_width)))

    return audio


class StereoFOADataset(Dataset):
    """Paired stereo-condition and FOA-target wav dataset."""

    def __init__(
        self,
        root,
        split=None,
        sample_rate=24000,
        clip_duration=None,
        random_crop=True,
    ):
        self.root = Path(root)
        if split:
            self.root = self.root / split

        self.stereo_dir = self.root / "stereo"
        self.foa_dir = self.root / "foa"
        self.sample_rate = sample_rate
        self.target_length = (
            int(round(sample_rate * clip_duration)) if clip_duration else None
        )
        self.random_crop = random_crop

        if not self.stereo_dir.is_dir() or not self.foa_dir.is_dir():
            raise RuntimeError(
                f"Expected paired folders {self.stereo_dir} and {self.foa_dir}."
            )

        stereo_files = sorted(self.stereo_dir.glob("*.wav"))
        self.pairs = []
        for stereo_path in stereo_files:
            foa_path = self.foa_dir / stereo_path.name
            if foa_path.exists():
                self.pairs.append((stereo_path, foa_path))

        if not self.pairs:
            raise RuntimeError(f"No paired stereo/FOA wav files found under {self.root}.")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        stereo_path, foa_path = self.pairs[idx]

        stereo = _load_audio(stereo_path, self.sample_rate, expected_channels=2)
        foa = _load_audio(foa_path, self.sample_rate, expected_channels=4)

        start = _crop_start(
            (stereo.shape[1], foa.shape[1]),
            self.target_length,
            self.random_crop,
        )
        stereo = _crop_or_pad(stereo, self.target_length, start)
        foa = _crop_or_pad(foa, self.target_length, start)

        return {
            "dataset_name": "StereoFOA",
            "stereo": torch.from_numpy(stereo),
            "foa": torch.from_numpy(foa),
            "path": str(stereo_path),
        }
