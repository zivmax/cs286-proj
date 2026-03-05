# Cryo-EM Particle Picking

Minimal notes on how to set up the environment with `uv`, preprocess the raw EMPIAR micrographs into tiled manifests, train the available models, and run evaluation or visualization.

## Environment (uv)
- Prereqs: [uv](https://docs.astral.sh/uv/) installed on your PATH.
- Create the virtual environment and install dependencies from `pyproject.toml`:

```sh
uv sync
```

- Run commands without activating the venv via `uv run ...`, or activate if you prefer:

```sh
.venv\Scripts\activate  # Windows PowerShell
```

```sh
source .venv/bin/activate  # Linux / macOS
```

## Data layout
- Expected raw structure (one or more `empiar_*` datasets) under `data/raw`:
	- `empiar_xxxxx/micrograph/*.mrc`
	- `empiar_xxxxx/train.star`, `empiar_xxxxx/eval.star` (particle coords)
	- `data/raw/boxsize.csv` mapping `dataset_id,box_size` (pixels) used to size Gaussian heatmaps.
- Preprocessing writes tiled datasets and manifests to `data/ds4_tiled` (configurable via `--out-dir`).

## Preprocess (tiling + heatmaps)
`src/preprocess.py` tiles each micrograph, preprocesses it (crop, denoise, normalize), and produces `manifest_train.csv` / `manifest_eval.csv` per dataset with NPZ tiles.

Typical run (downsample by 4 and use 256px tiles with 64px overlap):

```sh
uv run -m src.preprocess \
	--src-dir data/raw \
	--out-dir data/ds4_tiled \
	--workers 6 \
	--downsample-factor 4 \
	--boxsize-csv data/raw/boxsize.csv \
	--tile-size 256 \
	--overlap 64
```

Flags you might tweak:
- `--disable-tiling` to emit one preprocessed micrograph per file (no tiles).
- `--default-box-size` if a dataset is missing from `boxsize.csv`.
- `--debug-one --debug-output path/to/preview.png` to visualize a single tile/heatmap pair.

## Training
`src/train.py` consumes tiled manifests (auto-discovers `manifest_train.csv`/`manifest_eval.csv` under `--data-root`). BF16 autocast is on by default; add `--no-bf16` if unsupported.

Enhanced U-Net (attention):

```sh
uv run python -m src.train \
	--data-root data/ds4_tiled \
	--epochs 100 \
	--batch-size 64 \
	--checkpoint-dir checkpoints/ds4/enhanced-unet \
	--num-workers 6 \
	--cache-ratio 0 \
	--model enhanced-unet \
	--device cuda:0 \
	--model-width-mult 1 \
	--pos-weight 10
```

Vanilla U-Net:

```sh
uv run python -m src.train \
	--data-root data/ds4_tiled \
	--epochs 100 \
	--batch-size 64 \
	--checkpoint-dir checkpoints/ds4/vanilla-unet \
	--num-workers 6 \
	--cache-ratio 0 \
	--model vanilla-unet \
	--device cuda:0 \
	--model-width-mult 1 \
	--pos-weight 10
```

Topaz baseline:

```sh
uv run python -m src.train \
	--data-root data/ds4_tiled \
	--epochs 100 \
	--batch-size 16 \
	--checkpoint-dir checkpoints/baselines/topaz-ds4 \
	--num-workers 6 \
	--cache-ratio 0 \
	--model topaz \
	--device cuda:1 \
	--model-width-mult 0.5 \
	--pos-weight 10
```

Cryolo baseline (explicit manifests):

```sh
uv run python -m src.train \
	--model cryolo \
	--train-manifest data/ds4_tiled/empiar_*/manifest_train.csv \
	--val-manifest data/ds4_tiled/empiar_*/manifest_eval.csv \
	--checkpoint-dir checkpoints/baselines/cryolo-ds4 \
	--batch-size 64 \
	--num-workers 3 \
	--device cuda:1 \
	--model-width-mult 0.75 \
	--pos-weight 10
```

Notes:
- Use `--resume` or `--resume-from path/to/checkpoint.pt` to continue training.
- `--grad-scaling` is available if BF16 on CUDA needs extra stability.

## Evaluation
`src/evaluate.py` loads a checkpoint and evaluates all `manifest_eval.csv` files under a root.

```sh
uv run python -m src.evaluate \
	--checkpoint checkpoints/ds4/enhanced-unet/best.pt \
	--data-root data/ds4_tiled \
	--out-dir output/eval_ds4_enhanced_unet \
	--device cuda:0 \
	--threshold 0.5 \
	--min-distance 90
```

Outputs per-dataset metrics plus an `overall_results.txt` summary in `--out-dir`. Adjust `--manifest-pattern` if your eval manifests use a different filename.

## Inference and visualization
- Quick qualitative check on a tiled manifest sample:

```sh
uv run python -m src.inference \
	--tile-manifest data/ds4_tiled/empiar_10576/manifest_eval.csv \
	--viz-sample \
	--viz-sample-idx 0 \
	--checkpoint checkpoints/ds4/enhanced-unet/best.pt \
	--viz-output figures/qualitative/sample.png
```

- Full micrograph inference to STAR (expects `micrograph/*.mrc` under `--input-dir`):

```sh
uv run python -m src.inference \
	--input-dir data/raw/empiar_10576 \
	--checkpoint checkpoints/ds4/enhanced-unet/best.pt \
	--output-star output/pred_result.star \
	--threshold 0.1 \
	--tile-size 1024 \
	--overlap 256
```

## End-to-end checklist
1) `uv sync`
2) Preprocess raw micrographs into tiles/manifests.
3) Train a model of choice and keep `best.pt` from `--checkpoint-dir`.
4) Evaluate with `src.evaluate.py` and (optionally) run visualization/inference for qualitative results.
