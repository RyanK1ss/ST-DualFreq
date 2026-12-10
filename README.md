# ST-DualFreq

Research code for moving object detection in satellite videos, built on DSFNet.
The implementation includes High-Frequency Perception (HFP), Temporal Spectral
Gating (TSG), and Temporal Difference Convolution (TDC).

This repository provides the network implementation, training and inference
scripts, and evaluation tools. **Pretrained ST-DualFreq weights will be released
in this repository at a later date.** See [release status](docs/RELEASE_STATUS.md)
for the current validation scope and [model structure](docs/MODELS.md) for the
implementation and supervision settings.

## Structure

```text
lib/models/st_dualfreq.py  ST-DualFreq detector and temporal stream
lib/models/modules/       HFP, TSG and TDC implementations
lib/models/backbones/     Inherited DLA and feature aggregation
lib/                      Datasets, losses, trainer and shared utilities
train.py / train_mtb.py     VISO / SatMTB training
testSaveMat.py             VISO inference with COCO JSON and MAT export
test_mtb.py                SatMTB inference with class-aware COCO JSON export
eval_mtb_multi.py          SatMTB fixed-threshold micro / per-class metrics
eval_mtb_pr_ap.py          SatMTB AP, fixed-threshold and best-F1 summaries
run.py                     Dispatcher for the documented commands
tools/evaluate_viso.py     Parameterized VISO XML/MAT evaluation
tools/legacy/              Archived experimental utilities; inspect before use
docs/                     Installation, data, evaluation and version notes
third_party/              Alternative Windows DCNv2 source
```

All commands below run from the repository root. `ST_DualFreq` and `DSFNet_with_Static` instantiate
the same implementation; `ST_DualFreq` is the default and the old name remains
a compatible alias. Checkpoint parameter names are preserved. The default output
folder now uses `ST_DualFreq`; use the legacy name to keep the old folder naming.
The maintained registry supports `ST_DualFreq` and its legacy
`DSFNet_with_Static` alias. Baseline implementations are not bundled; consult
the [original DSFNet project](https://github.com/ChaoXiao12/Moving-object-detection-DSFNet)
for the baseline code.

## Setup

Read [installation](docs/INSTALL.md) first: the DCNv2 and NMS native extensions
must be built for your own environment. Then prepare your own licensed datasets
as described in [datasets](docs/DATASETS.md). No dataset or trained checkpoint is
included in this repository. The current backbone initializer requires the
ImageNet DLA-34 file at `checkpoints/dla34-ba72cf86.pth` (relative to the repo
root), including before loading a detector checkpoint. See [models](docs/MODELS.md).

## Datasets and pretrained weights

We use the dataset resources provided through the
[HiEUM project](https://github.com/ChaoXiao12/Moving-object-detection-in-satellite-videos-HiEUM).
Please follow its README's dataset download link. The currently listed dataset
mirror is [Baidu Netdisk](https://pan.baidu.com/s/16a2NmJuWeZ4Ywn0MKiF6Vg?pwd=s662)
(extraction code: `s662`). See [dataset layout](docs/DATASETS.md) for the VISO and
SatMTB paths expected by this implementation. Dataset files are not redistributed
in this repository.

Our trained ST-DualFreq weights will be published here later. The model weights
provided by HiEUM belong to that method and are not ST-DualFreq checkpoints.

## Training

The commands below run this snapshot's supervision settings. They are examples,
not verified commands for reproducing the manuscript's final reported results.

```bash
python run.py train-viso --model_name ST_DualFreq --datasetname viso --data_dir ./data/VISO --gpus 0,1 --batch_size 2 --lr 0.000125 --lr_step 30,45 --num_epochs 55 --seqLen 5 --K 256
python run.py train-satmtb --model_name ST_DualFreq --datasetname satmtb --data_dir ./data/SatMTB --gpus 0,1 --batch_size 2 --lr 0.000125 --lr_step 30,45 --num_epochs 55 --seqLen 5 --K 256
```

`--batch_size` is the DataLoader batch size, not a per-GPU batch size. The existing
scripts evaluate the split named `test` during training and use its AP50 to select
`model_best.pth`. Verify and document your actual split roles before using that
checkpoint selection procedure for a held-out benchmark. An independent validation
manifest is not included.

## Inference

Supply a checkpoint matching the dataset and number of classes. Replace the
example checkpoint names with your own files.

```bash
python run.py infer-viso --model_name ST_DualFreq --datasetname viso --data_dir ./data/VISO --load_model ./checkpoints/viso.pth --gpus 0 --show_results false
python run.py infer-satmtb --model_name ST_DualFreq --datasetname satmtb --data_dir ./data/SatMTB --load_model ./checkpoints/satmtb.pth --gpus 0 --show_results false
```

Outputs are under `weights/<datasetname>/<model_name>/results/`. VISO additionally
exports `<result_name>_mat/`. SatMTB uses JSON as its canonical output because the
legacy MAT format omits category IDs. Use separate output roots (`--save_dir`)
when repeated runs would otherwise overwrite a result with the same name.

## Evaluation from saved predictions

Existing MAT/JSON predictions can be evaluated without running inference again.
Use the confidence threshold belonging to your experiment. The thresholds below
are illustrative inputs, not a claim of identical cross-dataset protocols.

```bash
python run.py eval-viso --data-dir ./data/VISO --mat-dir ./path/to/viso_mat --sequences 002 003 005 006 008 009 010 --ious 0.05 0.1 0.2 --conf 0.3 --output ./outputs/viso_metrics.json
python run.py eval-satmtb --gt ./data/SatMTB/instances_SatMTB_test_3cate.json --det ./path/to/satmtb_predictions.json --conf 0.15 --iou 0.2
python run.py eval-satmtb-ap --gt ./data/SatMTB/instances_SatMTB_test_3cate.json --det ./path/to/satmtb_predictions.json --conf 0.15 --ious 0.2 0.5
```

Read [evaluation details](docs/EVALUATION.md) before comparing numbers. VISO uses
Hungarian matching; SatMTB uses class-wise score-ordered greedy matching. The two
scripts do not define the same aggregation. The new VISO wrapper fixes a legacy
score/row filtering bug; historical numbers need comparison before being labeled
bit-for-bit reproduced.

`python run.py --help` lists commands. `python run.py --dry-run infer-viso ...`
prints the command without starting inference. Training and inference subcommands
still require the native extensions even for their original script's `--help`.

## Attribution and licensing

This implementation builds on
[DSFNet](https://github.com/ChaoXiao12/Moving-object-detection-DSFNet), with dataset
resources obtained through
[HiEUM](https://github.com/ChaoXiao12/Moving-object-detection-in-satellite-videos-HiEUM).
See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for inherited components and
retained license notices. A repository-wide license has not yet been assigned;
existing third-party terms remain applicable.
