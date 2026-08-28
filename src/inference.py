from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

try:
    from .dataset import NUM_BANDS, SolafuneTestDataset
    from .model import PrecipitationUNet
except ImportError:
    from dataset import NUM_BANDS, SolafuneTestDataset
    from model import PrecipitationUNet


CFG = {
    "img_size": 128,
    "target_size": 41,
    "seq_len": 3,
    "num_bands": NUM_BANDS,
    "base_ch": 32,
}
THR_GLOBAL = 0.0


def load_model(checkpoint_path: Path, device: torch.device) -> PrecipitationUNet:
    model = PrecipitationUNet(
        seq_len=CFG["seq_len"],
        base_ch=CFG["base_ch"],
        img_size=CFG["img_size"],
        out_size=CFG["target_size"],
        num_bands=CFG["num_bands"],
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def write_prediction_tif(path: Path, prediction: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=prediction.shape[0],
        width=prediction.shape[1],
        count=1,
        dtype="float32",
        transform=from_origin(0, 0, 1, 1),
    ) as dst:
        dst.write(prediction.astype(np.float32), 1)


def run_inference(
    data_root: Path,
    evaluation_csv: Path,
    checkpoint_paths: list[Path],
    output_dir: Path,
    batch_size: int = 16,
    num_workers: int = 0,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_df = pd.read_csv(evaluation_csv)
    dataset = SolafuneTestDataset(
        eval_df,
        data_root=data_root,
        seq_len=CFG["seq_len"],
        img_size=CFG["img_size"],
        num_bands=CFG["num_bands"],
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    per_model_preds: list[list[tuple[np.ndarray, str, str]]] = []
    for checkpoint_path in checkpoint_paths:
        model = load_model(checkpoint_path, device)
        preds_this = []
        with torch.no_grad():
            for frames, unique_ids, gpm_filenames, sensor_ids in tqdm(loader, desc=f"Infer {checkpoint_path.name}"):
                preds = model(frames.to(device), sensor_ids.to(device)).cpu().numpy().clip(0, None)
                for i in range(preds.shape[0]):
                    preds_this.append((preds[i, 0], str(unique_ids[i]), str(gpm_filenames[i])))
        per_model_preds.append(preds_this)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    output_dir.mkdir(parents=True, exist_ok=True)
    test_files_dir = output_dir / "test_files"
    test_files_dir.mkdir(exist_ok=True)

    rows = []
    n_models = len(per_model_preds)
    for i in range(len(eval_df)):
        stack = np.stack([per_model_preds[m][i][0] for m in range(n_models)], axis=0)
        mean_pred = stack.mean(axis=0)
        mean_pred[mean_pred < THR_GLOBAL] = 0.0
        unique_id = per_model_preds[0][i][1]
        gpm_filename = Path(per_model_preds[0][i][2]).name
        rows.append({"unique_id": unique_id, "gpm_imerg_filename": gpm_filename})
        write_prediction_tif(test_files_dir / gpm_filename, mean_pred)

    pd.DataFrame(rows).to_csv(output_dir / "evaluation_target.csv", index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Solafune precipitation nowcasting ensemble inference.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--evaluation-csv", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("submission"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_inference(
        data_root=args.data_root,
        evaluation_csv=args.evaluation_csv,
        checkpoint_paths=args.checkpoint,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
