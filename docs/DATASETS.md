# Dataset layout

## Data source and download

We use the dataset resources provided through the
[HiEUM project](https://github.com/ChaoXiao12/Moving-object-detection-in-satellite-videos-HiEUM),
which accompanies *Highly Efficient and Unsupervised Framework for Moving Object
Detection in Satellite Videos*. Download the data using the dataset link in that
project's README. Its currently listed mirror is
[Baidu Netdisk](https://pan.baidu.com/s/16a2NmJuWeZ4Ywn0MKiF6Vg?pwd=s662), with
extraction code `s662`. If the mirror changes, consult the HiEUM README for the
maintainers' current link.

Dataset files are hosted by the original providers and are not redistributed in
this repository. Retain their annotations and sequence splits, and follow the
providers' access and usage terms. The directory layouts below describe the
paths expected by this implementation; they do not define a new benchmark or
change the dataset annotations.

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
VISO preprocessing/split without recording the change. We follow the
re-annotated vehicle-detection resources associated with HiEUM; use the
provider's data and annotations from the download entry above.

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
