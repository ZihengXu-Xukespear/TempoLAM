# Adapted from UVD (MIT), revision e7d657a35912273604edeb1f1d7016bdfc206596.
# Original definitions below retained; imports restricted to numerical decomposition.
# See LICENSE and NOTICE.md in this directory.
from typing import NamedTuple,Callable,Literal
import numpy as np
import torch
from scipy.signal import argrelextrema,savgol_filter
from .kernel_reg import KernelRegression

class _Conversions:
    @staticmethod
    def any_to_numpy(value):
        return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
    @staticmethod
    def any_to_torch_tensor(value,device=None,**kwargs):
        return torch.as_tensor(value,device=device,**kwargs)
U=_Conversions()

class DecompMeta(NamedTuple):
    milestone_indices: list
    milestone_starts: list | None = None
    iter_curves: list[np.ndarray] | None = None


def embedding_decomp(
    embeddings: np.ndarray | torch.Tensor,
    normalize_curve: bool = True,
    min_interval: int = 18,
    window_length: int | None = None,
    smooth_method: Literal["kernel", "savgol"] = "kernel",
    extrema_comparator: Callable = np.greater,
    fill_embeddings: bool = True,
    return_intermediate_curves: bool = False,
    **kwargs,
) -> tuple[torch.Tensor | np.ndarray, DecompMeta]:
    if torch.is_tensor(embeddings):
        device = embeddings.device
        embeddings = U.any_to_numpy(embeddings)
    else:
        device = None
    # L, N
    assert embeddings.ndim == 2, embeddings.shape
    traj_length = embeddings.shape[0]

    cur_goal_idx = traj_length - 1
    goal_indices = [cur_goal_idx]
    cur_embeddings = embeddings[
        max(0, cur_goal_idx - (window_length or cur_goal_idx)) : cur_goal_idx + 1
    ]
    iterate_num = 0
    iter_curves = [] if return_intermediate_curves else None
    while cur_goal_idx > (window_length or min_interval):
        iterate_num += 1
        # get goal embedding
        goal_embedding = cur_embeddings[-1]
        distances = np.linalg.norm(cur_embeddings - goal_embedding, axis=1)
        if normalize_curve:
            distances = distances / np.linalg.norm(cur_embeddings[0] - goal_embedding)

        x = np.arange(
            max(0, cur_goal_idx - (window_length or cur_goal_idx)), cur_goal_idx + 1
        )

        if smooth_method == "kernel":
            smooth_kwargs = dict(kernel="rbf", gamma=0.08)
            smooth_kwargs.update(kwargs or {})
            kr = KernelRegression(**smooth_kwargs)
            kr.fit(x.reshape(-1, 1), distances)
            distance_smoothed = kr.predict(x.reshape(-1, 1))
        elif smooth_method == "savgol":
            smooth_kwargs = dict(window_length=85, polyorder=2, mode="nearest")
            smooth_kwargs.update(kwargs or {})
            distance_smoothed = savgol_filter(distances, **smooth_kwargs)
        elif smooth_method is None:
            distance_smoothed = distances
        else:
            raise NotImplementedError(smooth_method)

        if iter_curves is not None:
            iter_curves.append(distance_smoothed)

        extrema_indices = argrelextrema(distance_smoothed, extrema_comparator)[0]
        x_extrema = x[extrema_indices]

        update_goal = False
        for i in range(len(x_extrema) - 1, -1, -1):
            if cur_goal_idx < min_interval:
                break
            if (
                cur_goal_idx - x_extrema[i] > min_interval
                and x_extrema[i] > min_interval
            ):
                cur_goal_idx = x_extrema[i]
                update_goal = True
                goal_indices.append(cur_goal_idx)
                break

        if not update_goal or cur_goal_idx < min_interval:
            break
        cur_embeddings = embeddings[
            max(0, cur_goal_idx - (window_length or cur_goal_idx)) : cur_goal_idx + 1
        ]

    goal_indices = goal_indices[::-1]
    if fill_embeddings:
        milestone_embeddings = np.concatenate(
            [embeddings[goal_indices[0], ...][None]]
            + [
                np.full((end - start, *embeddings.shape[1:]), embeddings[end, ...])
                for start, end in zip([0] + goal_indices[:-1], goal_indices)
            ],
        )
        if device is not None:
            milestone_embeddings = U.any_to_torch_tensor(
                milestone_embeddings, device=device
            )
    else:
        milestone_embeddings = None
    return milestone_embeddings, DecompMeta(
        milestone_indices=goal_indices, iter_curves=iter_curves
    )

