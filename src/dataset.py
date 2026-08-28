from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

NUM_BANDS = 16
SAT2IDX = {"himawari": 0, "goes": 1, "meteosat": 2}


def detect_satellite(height: int) -> str:
    if height <= 100:
        return "himawari"
    if height <= 142:
        return "goes"
    return "meteosat"


@dataclass(frozen=True)
class BandStats:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def default(cls, num_bands: int = NUM_BANDS) -> "BandStats":
        return cls(mean=np.zeros(num_bands, dtype=np.float32), std=np.ones(num_bands, dtype=np.float32))


def normalize_bands(array: np.ndarray, stats: BandStats | None = None) -> np.ndarray:
    stats = stats or BandStats.default(array.shape[0])
    mean = stats.mean.reshape(-1, 1, 1)
    std = np.maximum(stats.std.reshape(-1, 1, 1), 1e-6)
    return (array - mean) / std


def read_satellite_tif(path: Path, num_bands: int = NUM_BANDS) -> tuple[np.ndarray, str]:
    with rasterio.open(path) as src:
        array = src.read().astype(np.float32)
        satellite = detect_satellite(src.height)

    if array.shape[0] < num_bands:
        pad = np.zeros((num_bands - array.shape[0], array.shape[1], array.shape[2]), dtype=np.float32)
        array = np.concatenate([array, pad], axis=0)
    return array[:num_bands], satellite


def resize_tensor(array: np.ndarray, size: int) -> np.ndarray:
    tensor = torch.from_numpy(array).unsqueeze(0)
    tensor = F.interpolate(tensor, size=(size, size), mode="bilinear", align_corners=False)
    return tensor.squeeze(0).numpy().astype(np.float32)


def build_tif_index(data_root: Path) -> dict[str, Path]:
    return {path.name: path for path in data_root.rglob("*.tif")}


def resolve_frame_names(row: pd.Series, seq_len: int) -> list[str]:
    candidate_columns = [
        [f"input_{i}" for i in range(seq_len)],
        [f"frame_{i}" for i in range(seq_len)],
        [f"t-{i}" for i in reversed(range(seq_len))],
        [f"image_{i}" for i in range(seq_len)],
    ]
    for columns in candidate_columns:
        if all(col in row.index for col in columns):
            return [str(row[col]) for col in columns]

    tif_values = [str(value) for value in row.values if isinstance(value, str) and value.lower().endswith(".tif")]
    if len(tif_values) < seq_len:
        raise ValueError("Row does not contain enough .tif frame references")
    return tif_values[:seq_len]


def load_frame_stack(
    frame_names: Iterable[str],
    tif_index: dict[str, Path],
    img_size: int,
    num_bands: int = NUM_BANDS,
    band_stats: BandStats | None = None,
) -> tuple[torch.Tensor, int]:
    frames = []
    satellite_ids = []
    for frame_name in frame_names:
        path = tif_index.get(Path(frame_name).name)
        if path is None:
            raise FileNotFoundError(f"Frame not found: {frame_name}")
        array, satellite = read_satellite_tif(path, num_bands=num_bands)
        array = normalize_bands(array, band_stats)
        array = resize_tensor(array, img_size)
        frames.append(array)
        satellite_ids.append(SAT2IDX[satellite])

    return torch.from_numpy(np.stack(frames)).float(), int(round(float(np.median(satellite_ids))))


class SolafuneDataset(Dataset):
    def __init__(
        self,
        data_root: str | Path,
        csv_name: str = "train_dataset.csv",
        seq_len: int = 3,
        img_size: int = 128,
        target_size: int = 41,
        num_bands: int = NUM_BANDS,
        band_stats: BandStats | None = None,
    ) -> None:
        self.data_root = Path(data_root)
        self.df = pd.read_csv(self.data_root / csv_name)
        self.seq_len = seq_len
        self.img_size = img_size
        self.target_size = target_size
        self.num_bands = num_bands
        self.band_stats = band_stats
        self.tif_index = build_tif_index(self.data_root)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row = self.df.iloc[index]
        frame_names = resolve_frame_names(row, self.seq_len)
        frames, satellite_id = load_frame_stack(
            frame_names,
            self.tif_index,
            self.img_size,
            num_bands=self.num_bands,
            band_stats=self.band_stats,
        )
        target_name = str(row.get("gpm_imerg_filename", ""))
        target_path = self.tif_index.get(Path(target_name).name)
        if target_path is None:
            raise FileNotFoundError(f"Target not found: {target_name}")
        with rasterio.open(target_path) as src:
            target = src.read(1).astype(np.float32)
        target = resize_tensor(target[None, ...], self.target_size)
        return frames, torch.tensor(satellite_id, dtype=torch.long), torch.from_numpy(target).float()


class SolafuneTestDataset(Dataset):
    def __init__(
        self,
        evaluation_csv: str | Path | pd.DataFrame,
        data_root: str | Path,
        seq_len: int = 3,
        img_size: int = 128,
        num_bands: int = NUM_BANDS,
        band_stats: BandStats | None = None,
    ) -> None:
        self.df = evaluation_csv.copy() if isinstance(evaluation_csv, pd.DataFrame) else pd.read_csv(evaluation_csv)
        self.df = self.df.reset_index(drop=True)
        self.data_root = Path(data_root)
        self.seq_len = seq_len
        self.img_size = img_size
        self.num_bands = num_bands
        self.band_stats = band_stats
        self.tif_index = build_tif_index(self.data_root)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, str, str, torch.Tensor]:
        row = self.df.iloc[index]
        frame_names = resolve_frame_names(row, self.seq_len)
        frames, satellite_id = load_frame_stack(
            frame_names,
            self.tif_index,
            self.img_size,
            num_bands=self.num_bands,
            band_stats=self.band_stats,
        )
        unique_id = str(row["unique_id"])
        gpm_filename = str(row["gpm_imerg_filename"])
        return frames, unique_id, gpm_filename, torch.tensor(satellite_id, dtype=torch.long)
