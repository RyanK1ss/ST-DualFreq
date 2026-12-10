# Snapshot status

The implementation is publicly available at
[RyanK1ss/ST-DualFreq](https://github.com/RyanK1ss/ST-DualFreq).
The code was organized on 2026-12-10. Trained ST-DualFreq weights will be released
in this repository later; no detector checkpoint is currently included or linked.
Dataset downloads are provided through the
[HiEUM project](https://github.com/ChaoXiao12/Moving-object-detection-in-satellite-videos-HiEUM);
see [dataset documentation](DATASETS.md).

## Preserved implementation

- HFP, TSG and TDC model code, their parameters and checkpoint key names.
- Existing training hyperparameters (LR 1.25e-4, drops at 30/45, 55 epochs,
  DataLoader batch size 2, seed 317, sequence length 5 and top-K 256).
- User-updated weighted Focal Loss (positive term x1.5), L1 regression, and VISO
  training's NWD-derived radius floor. SatMTB retains its IoU target radius.
  Loss and dataset source files were not changed during the network refactor.
- Existing SatMTB metrics and the underlying VISO matching algorithm.

## Organization and portability changes

- Added documentation, dependency lists, ignored paths and third-party notices.
- Linked the original DSFNet project for attribution and baseline code; grouped
  experimental root scripts in `tools/legacy` and Windows DCNv2 sources in
  `third_party/DCNv2_windows`.
- Made `ST_DualFreq` the canonical model entry/default; kept `DSFNet_with_Static`
  as a legacy alias. Its default output-folder name now follows `ST_DualFreq`.
- Split HFP, TSG, TDC, inherited DLA support and shared checkpoint I/O into
  dedicated files. Kept historical module attributes/state_dict keys and the
  legacy model-name alias; removed dead commented implementations from maintained
  core files. The supported import paths are listed in `MODELS.md`.
- Model registry imports only the selected model; profiling no longer runs from
  `stNet.py`. Loss and dataset code were not changed by the network refactor.
  Registry entries for baseline files absent from this release were removed.
- Removed dataset import-time command-line parsing and output-directory creation.
- Fixed boolean parsing (`--show_results false`), normalized data roots and used
  recursive parent-directory creation.
- Inference now requires and honors `--load_model`, reuses a single results root,
  and uses dataset-instance category counts. SatMTB exports class-aware JSON by
  default instead of classless legacy MAT.
- Added a dispatcher and a VISO evaluator with explicit paths, thresholds and
  sequence IDs. The VISO wrapper fixes score/row masking, documented separately.
- Kept IDE files, machine-specific binaries/builds, the Windows ZIP, generated
  example plots, empty placeholders and syntax-invalid `viz_pr.py` outside the
  release tree in the external local backup. Archived scripts in `tools/legacy`
  are not maintained training or inference entry points.

## Needed before advertising full paper reproducibility

1. Confirm the intended per-dataset supervision settings and identify matching final checkpoints.
2. Document exact train/validation/test sequence manifests for the HiEUM-provided
   resources, including the role of the split named `test` during checkpoint
   selection.
3. Check existing predictions against the documented evaluation conventions,
   including the VISO masking correction and SatMTB rounded-score behavior.
4. Validate DCNv2/NMS compilation in a clean environment and run one real inference
   plus one training smoke check after the final server code is synchronized.
5. Confirm upstream redistribution terms, all authors' agreement and a suitable
   license for the new contributions; add the paper citation and checkpoint links
   when available.

No final checkpoint or numerical result is claimed by this cleaned snapshot.

## Local network-refactor checks (2026-12-10)

- Python sources compile; 28 active network/operator definitions preserve the
  original executable AST after normalizing renamed classes and docstrings.
- HFP (DCT on/off), TSG (time/FFT/none), all three TDC steps, and the complete
  temporal enhancement match the original forward and backward tensors exactly.
- One-class and three-class models retain all 623 state_dict entries and shapes,
  and strict loading succeeds. Random-input CUDA forward results for hm/wh/reg
  match exactly at input shape [1, 3, 5, 64, 64]. These checks use the existing
  local DCNv2 binary; they do not constitute a clean native-extension build.
- The DLA ImageNet loader was bypassed symmetrically during these equivalence
  checks, and no final server detector checkpoint or real dataset was evaluated.
- Dispatcher dry-run succeeds. Training/inference subcommand help is currently
  blocked by the unbuilt NMS extension; see `docs/INSTALL.md` for build steps.
