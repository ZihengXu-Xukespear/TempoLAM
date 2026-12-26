# External assets
Do not put datasets or pretrained weights in this code archive. Supply their locations in local configuration files.
Required assets: an official XR-1 checkpoint and its processor; DINOv2 ViT-B/14 code and weights; demonstration trajectories; benchmark installation/assets; a trained TempoLAM checkpoint produced by scripts/train.py.
The core tests generate synthetic arrays in temporary directories and do not require these assets.

The `readme/` directory contains the project banner, navigation icons, figures and silent 3× previews from the [TempoLAM project page](https://zihengxu-xukespear.github.io/research/tempolam/). The README links to the original videos and full-resolution figures. Training checkpoints and raw evaluation outputs are separate.
