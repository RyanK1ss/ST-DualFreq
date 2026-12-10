# Models and checkpoints

## Code map

| File | Responsibility |
| --- | --- |
| `lib/models/st_dualfreq.py` | `STDualFreq`, `TemporalStream`, factory `ST_DualFreq` |
| `lib/models/modules/hfp.py` | HFP spatial and channel interactions |
| `lib/models/modules/tsg.py` | Temporal spectral gating |
| `lib/models/modules/tdc.py` | TDC kernels, reparameterized branches, GroupNorm enhancement |
| `lib/models/backbones/dla.py` | Inherited DLA backbone and deformable feature aggregation |
| `lib/models/checkpoint.py` | Shared checkpoint load/save helpers |
| `lib/models/stNet.py` | Lazy model registry used by training/inference |
| `lib/models/DSFNet_with_Static.py`, `SpecMotion.py` | Historical import compatibility |

`--model_name ST_DualFreq` is the default. `DSFNet_with_Static` remains an alias.
`DSFNet` selects the inherited baseline; its implementation was not refactored.
The inherited dynamic variant remains registered. Other experimental model files
remain for traceability and are not the maintained ST-DualFreq entry point.
The backbone and two-stream detector derive from DSFNet; project naming does not
change that provenance (see `THIRD_PARTY_NOTICES.md`).

## Model interface

```python
from lib.models.st_dualfreq import ST_DualFreq
model = ST_DualFreq({'hm': 1, 'wh': 2, 'reg': 2})  # three hm classes for SatMTB
# outputs = model(video)  # video: [B, 3, 5, H, W]
```

The default HFP descriptor sizes are (8, 8) and (4, 4); DCT acts on the full
feature map, not independent patches. TSG uses lambda=0.2 and min_freq=1, with
the equivalent time-domain implementation by default. TDC enhancement follows
the third temporal stage and uses three difference branches plus 8-group
GroupNorm. Module attributes such as `hfp_level0`, `base3d.thfp`, and
`base3d.SpecMotion` are preserved to keep state_dict keys unchanged.

The factory retains `use_dct`, `tsg_mode`, and `use_tdc` keyword arguments.
`use_dct=False` retains the non-DCT attention path; `tsg_mode='none'` retains
attention and residual processing; `use_tdc=False` skips the enhancement in
forward but leaves its parameters registered. These switches should not be
silently interpreted as removing every parameter of a module. They are Python
factory options, not new dispatcher command-line flags.

## Supervision in this checkout

The network refactor leaves loss and dataset source files byte-for-byte intact.
`lib/loss/losses.py` weights the positive focal term by 1.5. Size/offset regression
remains L1. VISO training (`coco_rsdata.py`) uses
`max(int(radius_iou), int(-6.18 * log(0.6)))`, clamped to be nonnegative (NWD
floor 3). SatMTB training (`coco_mtb.py`) still uses the IoU-derived radius.
The VISO inference dataset (`coco.py`) also retains its IoU target generator;
those targets do not change pure prediction decoding. Confirm the intended
per-dataset training recipe when selecting release checkpoints.

## Initialization and checkpoints

The current DLA initializer loads `checkpoints/dla34-ba72cf86.pth` relative to
the process working directory and raises an error if it is missing. Run commands
from the repo root or use `run.py`, which sets the child working directory. This
initialization also occurs before loading a detector checkpoint; the refactor
preserves this existing behavior. Obtain the original DLA-34 ImageNet weights
from the authorized upstream provider. No weights are included here.

Supply the matching one-class VISO or three-class SatMTB detector checkpoint
with `--load_model`. The loader expects a dictionary with `state_dict` and
`epoch`, removes a DataParallel `module.` prefix, and logs missing or mismatched
parameters. It uses non-strict loading: review those messages before treating a
checkpoint as fully matched. Historical network-local load/save imports now use
the same helper as training; optimizer return without resume starts at epoch 0.

Moving Python classes to new files does not change parameter keys. The old
`DLASeg`, `baseNet3D`, and `SpecMotion_Ultimate` class names remain aliases.
This compatibility is for the existing state_dict checkpoint workflow; no
conversion of arbitrary external serialized objects has been performed.

Record the dataset/split manifests, commit, supervision variant, seed, class
mapping, checkpoint-selection rule and evaluation command when publishing
weights. No final ST-DualFreq checkpoint has been verified or linked yet. DSFNet
weights linked in the preserved upstream README are upstream assets.
