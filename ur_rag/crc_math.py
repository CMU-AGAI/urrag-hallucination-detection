from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np


def get_lhat(
    losses: np.ndarray,
    alpha: float,
    B: float = 1.0,
    *,
    ship_increases_with_threshold: bool = True,
) -> Tuple[int, float]:
    """
    Choose a threshold index j_hat on a discrete grid using a *high-probability*
    CRC-style upper confidence bound (Hoeffding-UCB, union bound over the m grid points):

        mean_loss_j = mean_i losses[i,j]
        rad = B * sqrt( log(2m/delta) / (2n) )
        upper_j = min(B, mean_loss_j + rad)

    losses: shape (n_examples, m_grid), values in [0, B] (typically 0/1).

    Selection logic (maximize coverage subject to upper_j <= alpha):

      - ship_increases_with_threshold=True:
          Increasing j => ships more (coverage increases) => losses typically increase.
          Pick the LARGEST valid j.

      - ship_increases_with_threshold=False:
          Increasing j => ships less (coverage decreases) => losses typically decrease.
          Pick the SMALLEST valid j.

    When no index is valid there is no certified threshold. We still return the
    most conservative index (True -> j=0, False -> j=m-1) and its bound, which is
    then > alpha. That grid point would still ship the examples sitting exactly on
    it, so callers must check `bound > alpha` and make the tier ship nothing.

    NOTE: delta is FIXED, not a new user-facing hyperparam.
    """
    losses = np.asarray(losses, dtype=float)

    if losses.ndim != 2:
        raise ValueError(f"losses must be 2D array (n,m). Got shape={losses.shape}")

    n, m = losses.shape
    if n <= 0 or m <= 0:
        raise ValueError(f"losses must be non-empty. Got shape={losses.shape}")

    alpha = float(alpha)
    B = float(B)

    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"alpha must be in (0,1]. Got alpha={alpha}")
    if not (B > 0.0):
        raise ValueError(f"B must be > 0. Got B={B}")
    if not np.isfinite(losses).all():
        raise ValueError("losses contains NaN/Inf")
    if (losses < 0.0).any() or (losses > B + 1e-12).any():
        raise ValueError(f"losses must lie in [0,B]. Found outside with B={B}")

    mean_loss = losses.mean(axis=0)  # (m,)

    # Fixed constant (not exposed as a tunable hyperparameter)
    delta = 0.05
    rad = B * np.sqrt(np.log((2.0*m)/delta) / (2.0 * n))

    upper = np.minimum(B, mean_loss + rad)

    valid = np.nonzero(upper <= alpha)[0]

    if valid.size == 0:
        j_hat = 0 if ship_increases_with_threshold else (m - 1)
    else:

        j_hat = int(valid[-1] if ship_increases_with_threshold else valid[0])

    return j_hat, float(upper[j_hat])


def build_ret_loss_matrix(
    ret_scores: Sequence[float],
    fail_ret: Sequence[int],
    grid: Sequence[float],
) -> np.ndarray:
    """
    Build retrieval loss matrix for CRC.

    Shipping rule:
      Ship answer if r(x) >= lambda.

    Retrieval failure event:
      fail_ret == 1

    Loss:
      L_i^ret(lambda) = 1{ fail_ret_i == 1 AND r_i >= lambda }.
    """
    r = np.asarray(ret_scores, dtype=float)
    f = np.asarray(fail_ret, dtype=int)
    g = np.asarray(grid, dtype=float)

    if r.ndim != 1 or f.ndim != 1:
        raise ValueError("ret_scores and fail_ret must be 1D arrays")
    if r.shape[0] != f.shape[0]:
        raise ValueError("ret_scores and fail_ret must have same length")
    if g.ndim != 1 or g.size == 0:
        raise ValueError("grid must be a non-empty 1D array")
    if not np.isfinite(r).all() or not np.isfinite(g).all():
        raise ValueError("ret_scores/grid contains NaN/Inf")

    shipped = r[:, None] >= g[None, :]
    fail = (f == 1)[:, None]
    return (shipped & fail).astype(float)


def build_se_loss_matrix(
    se_scores: Sequence[float],
    fail_gen: Sequence[int],
    grid: Sequence[float],
) -> np.ndarray:
    """
    Build semantic entropy loss matrix for CRC.

    Shipping rule:
      Ship answer if SE(x) <= lambda.

    Generation failure event:
      fail_gen == 1

    Loss:
      L_i^gen(lambda) = 1{ fail_gen_i == 1 AND se_i <= lambda }.
    """
    s = np.asarray(se_scores, dtype=float)
    f = np.asarray(fail_gen, dtype=int)
    g = np.asarray(grid, dtype=float)

    if s.ndim != 1 or f.ndim != 1:
        raise ValueError("se_scores and fail_gen must be 1D arrays")
    if s.shape[0] != f.shape[0]:
        raise ValueError("se_scores and fail_gen must have same length")
    if g.ndim != 1 or g.size == 0:
        raise ValueError("grid must be a non-empty 1D array")
    if not np.isfinite(s).all() or not np.isfinite(g).all():
        raise ValueError("se_scores/grid contains NaN/Inf")

    shipped = s[:, None] <= g[None, :]
    fail = (f == 1)[:, None]
    return (shipped & fail).astype(float)


def build_unified_loss_matrix(
    unified_scores: Sequence[float],
    fail: Sequence[int],
    grid: Sequence[float],
) -> np.ndarray:
    """
    Build loss matrix for unified risk thresholding.

    Shipping rule:
      Ship answer if unified_risk(x) <= lambda.

    Failure event:
      fail == 1

    Loss:
      L_i(lambda) = 1{ fail_i == 1 AND unified_risk_i <= lambda }.
    """
    u = np.asarray(unified_scores, dtype=float)
    f = np.asarray(fail, dtype=int)
    g = np.asarray(grid, dtype=float)

    if u.ndim != 1 or f.ndim != 1:
        raise ValueError("unified_scores and fail must be 1D arrays")
    if u.shape[0] != f.shape[0]:
        raise ValueError("unified_scores and fail must have same length")
   
    if g.ndim != 1 or g.size == 0:
        raise ValueError("grid must be a non-empty 1D array")
    
    if not np.isfinite(u).all() or not np.isfinite(g).all():
        raise ValueError("unified_scores/grid contains NaN/Inf")

    shipped = u[:, None] <= g[None, :]
    fail_mask = (f == 1)[:, None]
    return (shipped & fail_mask).astype(float)