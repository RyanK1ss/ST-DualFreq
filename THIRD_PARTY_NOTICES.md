# Third-party components and attribution

This implementation derives from
[DSFNet](https://github.com/ChaoXiao12/Moving-object-detection-DSFNet).
The original DSFNet project is the reference for its code, paper and baseline
implementation. The inherited two-stream detector, DLA backbone and associated
utilities retain that provenance after the ST-DualFreq module reorganization.
The upstream project also credits CenterNet, DNANet, SORT and VISO.

Dataset resources used by this project are obtained through
[HiEUM](https://github.com/ChaoXiao12/Moving-object-detection-in-satellite-videos-HiEUM).
See [dataset documentation](docs/DATASETS.md) for the download entry and expected
layout. HiEUM is a data-resource source here; its published model weights are not
ST-DualFreq weights.

- **DSFNet:** a root license was not present in the supplied source snapshot.
  Its redistribution terms still require clarification with the upstream authors.
- **CenterNet / CornerNet-derived utilities:** existing headers are retained in
  model, data and loss files. In particular, `lib/loss/losses.py` includes a
  CornerNet BSD-style notice attributed to the University of Michigan (2018).
- **DCNv2:** source and supplied LICENSE files are retained in
  `lib/models/DCNv2` and `third_party/DCNv2_windows`. These carry the Charles
  Shang (2019) BSD-style notice.
- **SORT and other inherited utilities:** existing source notices are retained;
  applicable upstream terms continue to apply.
- **Datasets and model weights:** this repository does not distribute datasets
  or trained checkpoints. No distribution rights for external data or model
  weights are granted by this notice.

A repository-wide license has not yet been assigned. Existing component license
notices remain applicable; the absence of a root license does not itself grant
permission to use or redistribute code.
