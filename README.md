# EE559 Deep Learning Project - Group 37

## Project overview
We evaluated text and multimodal models for misogyny detection in online posts and memes as part of EPFL’s EE-559 Deep Learning course.

## Team
- Léontine Lefranc
- Clément Meddeb
- Axel Turin-Plessia

## Project Deliverables
- [Final Report](./Report_group37.pdf)
- [Project Poster](./Poster_345240_346164_362559.pdf)
- [Screencast](./Screencast_main.mov)

## Repository structure
```text
Deep_Learning_for_Online_Misogyny_Detection/
├── README.md
├── main.py              # archived results and optional evaluation
├── requirements.txt
├── .gitignore
├── scripts/             # data preparation and analysis scripts
├── scripts/training/    # training and fine-tuning scripts
├── datasets/            # synthetic examples and local external data
└── results/             # metrics, predictions, and model configurations
```

## Reproducibility

### 1. View the archived results

From the repository root, run the following command with Python 3.9 or later.
Only the standard library is required.

```bash
python main.py
```

The script summarizes RoBERTa predictions, error and bias analyses, synthetic
diagnostics and cached MAMI metrics from `results/`. It performs no downloads,
training or inference. The equivalent `--skip-mami-eval` option remains available.

### 2. Recompute metrics from saved checkpoints

Trained weights and external datasets are excluded. For evaluation or training,
install the dependencies in `requirements.txt` in a separate environment.
For MAMI evaluation, supply the validation TSV and training images described
below, a local `model.pt` in each of the four `results/results_*/` model
folders, and `model.safetensors` in the `best_model/` folders of
`roberta_base`, `roberta_mixed_post_ocr` and `roberta_mixed_synthetic`.

```bash
python main.py --refresh-mami-metrics
```

This runs inference on the held-out validation split. Recomputed metrics go
to `results/recomputed/validation/`. Use `--mami-split test` with the test TSV
and test images to evaluate that split separately.

To recompute the post/OCR error and bias analysis from saved predictions:

```bash
python scripts/analysis_step4.py \
  --predictions_path results/roberta_mixed_post_ocr/test_predictions.csv \
  --output_dir results/analysis_step4_roberta_mixed_post_ocr
```

To recompute the synthetic diagnostic benchmark with local RoBERTa weights in the indicated model directory:

```bash
python scripts/step4_synthetic_analysis.py \
  --model_path results/roberta_mixed_post_ocr/best_model \
  --output_dir results/synthetic_diagnostics
```

### 3. Retrain or fine-tune models

Prepare the external data as described below. Training generally requires a
GPU and access to the pretrained backbones. Multimodal runs also require the
corresponding fine-tuned text checkpoints. See the [training instructions](scripts/training/README.md)
for individual experiments.

Examples:

```bash
python scripts/training/roberta_base.py
python scripts/training/roberta_emoji.py
python scripts/training/roberta_mixed.py
python scripts/training/roberta_synthetic.py
python scripts/training/clip_mami_step5.py
python scripts/training/multimodal_roberta_base_step5.py
python scripts/training/multimodal_roberta_synthetic_step5.py
python scripts/training/multimodal_roberta_FT_step5.py
```

The reported mixed synthetic run used a 20% synthetic share and
`synthetic_sampling=auto`. The run reused examples from the 2,000-row pool. If the intended setup
is "synthetic examples passed once" (about 8% synthetic share), retrain
`roberta_synthetic.py` with a without-replacement setup/output directory and
then retrain the corresponding `roberta_synthetic + CLIP` model.

## Datasets

The original synthetic examples are included in [datasets/synthetic/](datasets/synthetic/).
For text experiments, prepare EDOS, Hatemoji and Online Misogyny data with
the following commands. Before running OCR, supply the Online Misogyny images
in `datasets/online-misogyny-eacl2021-main/data/dataset_post_images/`.

```bash
python scripts/load_external_datasets.py --print-summary
python scripts/generate_ocr_results.py
python scripts/merge_ocr_with_labels.py
python scripts/create_mixed_roberta_dataset.py
```

What these commands do:

- `load_external_datasets.py` downloads/normalizes EDOS, Online Misogyny CSV
  labels, and Hatemoji CSV files under `datasets/`.
- `generate_ocr_results.py` runs EasyOCR on Online Misogyny images and writes
  `.easyocr/ocr_results.csv`.
- `merge_ocr_with_labels.py` combines `final_labels.csv` with OCR text and
  writes `datasets/post_ocr_dataset.csv`.
- `create_mixed_roberta_dataset.py` creates the mixed RoBERTa train/validation
  and held-out post/OCR test splits under `datasets/roberta_mixed_post_ocr/`.

The MAMI image dataset is not tracked in this repository. Download it manually
from the shared Google Drive folder:

```text
https://drive.google.com/drive/folders/1x04eqdhH_JBadUeutIf02szK_778mmHH?usp=sharing
```

If the downloaded archive asks for a password, use:

```text
*MaMiSemEval2022!
```

Then extract or move the dataset so that it is placed at:

```text
datasets/MAMI/
├── train.tsv
├── validation.tsv
├── test.tsv
└── MAMI_2022_images/
    ├── training_images/
    └── test_images/
```

## Results and model artifacts

The following directories contain saved outputs and configurations. Place
external checkpoints in the corresponding model directories for inference.

```text
results/roberta_base/
results/roberta_emoji/
results/roberta_mixed_post_ocr/
results/roberta_mixed_synthetic/
results/results_clip_mami/
results/results_multimodal_roberta_base/
results/results_multimodal_roberta_synthetic/
results/results_multimodal_weighted/
results/analysis_step4_roberta_mixed_post_ocr/
results/synthetic_diagnostics/
```

The archived predictions and metrics are sufficient for the default summary.

## Mixed Real/Synthetic RoBERTa Fine-Tuning

The mixed real/synthetic experiment keeps the model grounded in the original
mixed real training split while adding synthetic examples as a smaller
augmentation source.

Supply the fine-tuned post/OCR checkpoint at `--base_model_path` and the generated
real splits before running the 80/20 experiment.

```bash
python scripts/training/roberta_synthetic.py \
  --base_model_path results/roberta_mixed_post_ocr/lr2e-5_seed42/best_model \
  --real_train_path datasets/roberta_mixed_post_ocr/train.csv \
  --real_val_path datasets/roberta_mixed_post_ocr/val.csv \
  --synthetic_train_path datasets/synthetic/synthetic_train_set.jsonl \
  --synthetic_ratio 0.20 \
  --synthetic_sampling auto \
  --output_dir results/roberta_mixed_real80_synthetic20_lr5e-6_seed42 \
  --epochs 1 \
  --batch_size 16 \
  --learning_rate 5e-6 \
  --seed 42 \
  --tune_threshold
```

The script keeps all real training examples and samples synthetic examples so
that they represent about 20% of the final training set. If the synthetic pool
is too small, `--synthetic_sampling auto` samples with replacement. Checkpoint
selection uses only the real validation split. With `--tune_threshold`, the
decision threshold is selected on the real validation split by maximizing macro
F1 over thresholds from 0.05 to 0.95. Test data and synthetic diagnostic
benchmarks are never used for training, checkpoint selection, or threshold
tuning.

Outputs are saved under the chosen output directory, including model
checkpoints, configuration, training-data summaries, threshold metadata,
real-world and synthetic benchmark reports at threshold 0.5 and the tuned
threshold, confusion matrices, predictions, and `model_comparison.csv` when
previous result files are available.
