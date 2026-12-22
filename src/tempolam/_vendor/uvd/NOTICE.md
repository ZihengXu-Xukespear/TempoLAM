# UVD decomposition subset
Source: https://github.com/zcczhang/UVD/tree/e7d657a35912273604edeb1f1d7016bdfc206596
The DecompMeta and embedding_decomp definitions are extracted unchanged from uvd/decomp/decomp.py. Full-package RL/model/visualization imports are omitted. Tensor conversion helpers implement the operations needed by this function. This preserves the official numerical decomposition without installing UVD's Python3.9/Torch2.0 RL stack into the policy environment.

kernel_reg.py is retained from the same revision, including its Jan Hendrik Metzen BSD3 origin notice; its obsolete NumPy scalar type alias is mapped to built-in float for NumPy2 compatibility. UVD's MIT license is supplied separately. Kernel-regression attribution and BSD terms must be retained on redistribution. Scalar gamma is used in the supplied example; settings for original experiments must be supplied independently.
