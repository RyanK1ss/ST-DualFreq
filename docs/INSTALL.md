# Installation

The inspected local environment uses Python 3.8.20, PyTorch 1.11.0+cu113 and
Torchvision 0.12.0+cu113. This describes the local snapshot inspection, not a
successful clean installation or a complete paper training environment. Dependency
bounds in requirements.txt are a proposed compatibility baseline, not a tested lock.

1. Create an isolated Python environment and install a matched PyTorch/torchvision
   pair, with a suitable CUDA toolkit and C++ compiler for building extensions.
2. Install Python packages:

   ```bash
   python -m pip install -r requirements.txt
   ```

3. Build the DCNv2 used by the model (`lib/models/DCNv2/dcn_v2.py` imports `_ext`):

   ```bash
   python -m pip install --no-build-isolation ./lib/models/DCNv2
   ```

   This bundled implementation is old and may require toolchain-specific changes.
   The source from the supplied Windows variant is preserved separately at
   `third_party/DCNv2_windows`. Its original README/setup are retained. It is not
   selected automatically and the two implementations must not be mixed. Confirm
   API and binary compatibility before installing an alternative. No prebuilt
   machine-specific `.pyd`, `.so`, or build directory is distributed here.

4. Build the NMS extension in its source directory:

   ```bash
   cd lib/external
   python setup.py build_ext --inplace
   cd ../..
   ```

5. Check imports from the repository root:

   ```bash
   python -c "from lib.external.nms import soft_nms; from lib.models.stNet import get_det_net; print('imports OK')"
   ```

The current model initializer requires the local ImageNet DLA-34 file at
`checkpoints/dla34-ba72cf86.pth`, relative to the repository root. It does not
fetch that file automatically. This file is also needed before the current
initializer loads a full detector checkpoint. Obtain the authorized upstream
asset and place it there; `run.py` runs child scripts at the repository root.
Training/inference on CPU is not validated for these CUDA extensions.

Training/inference scripts import `lib.external.nms` before handling `--help`.
Build NMS before using their help commands as well. A successful top-level
`python run.py --help` only confirms the dispatcher, not native-extension setup.

Optional tracking/plotting scripts may need `requirements-tools.txt`. Inspect
`tools/legacy` before use: those scripts can contain experiment-specific paths
and are not the supported release entry points.
