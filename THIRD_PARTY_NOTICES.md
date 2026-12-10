# Third-party components and attribution

This project derives from the supplied DSFNet codebase. Its original README,
references and image assets are preserved under `docs/upstream/`.
The upstream README credits CenterNet, DNANet, SORT and VISO. This is an
attribution record, not a complete licensing clearance.

- **DSFNet:** original root license was not present in the supplied snapshot.
  Confirm redistribution terms with the upstream project before public release.
- **CenterNet / CornerNet-derived utilities:** retain all existing headers in
  model, data and loss files. In particular `lib/loss/losses.py` includes a
  CornerNet BSD-style notice attributed to the University of Michigan (2018).
- **DCNv2:** bundled sources and their supplied LICENSE files are preserved in
  `lib/models/DCNv2` and `third_party/DCNv2_windows`; these carry the Charles
  Shang (2019) BSD-style notice. Confirm completeness of the supplied notices
  against the original source before distribution.
- **SORT and other inherited utilities:** retain source notices and verify
  applicable upstream license text before redistribution.
- **Dataset and model weights:** no dataset/checkpoint distribution rights are
  granted by this repository; obtain permission from the respective providers.

No repository-wide LICENSE has been added because the inherited rights and
licensing of the new contributions have not yet been confirmed. Do not interpret
the absence of a license as a grant of permission to use or redistribute code.
