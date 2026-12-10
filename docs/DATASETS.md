# Dataset layout

Obtain data and permission from the original dataset providers. Dataset files,
annotations and split manifests are not supplied in this snapshot. The layout
below follows the current loaders, not a new definition of a public benchmark.

## VISO / DSFNet-preprocessed data

```text
VISO/
  annotations/
    train_mot.json
    test1024_mot.json
  <image paths exactly matching the annotation file_name values>
  labeleddata20230227/
    002/img1/<frame>.xml
    003/img1/<frame>.xml
    ...
```

The training loader is `lib/dataset/coco_rsdata.py`; inference uses `coco.py`.
They expect COCO-format image/annotation records for a single foreground class.
XML annotations are used by the VISO fixed-threshold evaluator. MAT files must
have corresponding sequence folders and frame stems. Do not substitute another
VISO preprocessing/split without recording the change. The official source paper,
provider links and exact training/validation/test manifests still need to be
confirmed for this release. The upstream README contains its original VISO link.

## SatMTB

```text
SatMTB/
  instances_SatMTB_train_3cate.json
  instances_SatMTB_test_3cate.json
  train/<sequence and frame files>
  test/<sequence and frame files>
```

The current loader uses category IDs `0: car`, `1: airplane`, `2: ship`.
Do not renumber the annotations without updating the loader and evaluator.
`--selected_cats car airplane ship` optionally selects a subset. The loader
currently limits samples to images containing a selected-category annotation;
record this sampling behavior when describing your evaluation coverage. Image
`file_name` values must resolve under the corresponding split directory.

The multi-frame loaders construct neighboring filenames from each annotated
frame. Inspect the existing sequence/frame naming convention before converting
new data; a collection of unrelated still images is not a substitute for the
expected temporal sequence. No automatic dataset conversion is provided here.
