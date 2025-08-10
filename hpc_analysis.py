#!/usr/bin/env python3
"""
HPC Optimization Demo: Cache-Aware Matrix Multiply

Loop strategies (clear names):
- row_outer_col_inner:  outer i (rows of A), inner j (cols of B)
- row_outer_k_inner:    outer i, inner j but accumulate along k first (good B locality)
- k_outer_col_inner:    outer k (shared dim), then i, inner j

Also includes a blocked (tiled) version.

Usage:
  python hpc_analysis.py  --n 512 --repeat 3 --verify
  python hpc_analysis.py  --n 1024 --repeat 3 --blocked 32 64 128 --verify
  python hpc_analysis.py  --orders row_outer_col_inner row_outer_k_inner k_outer_col_inner
"""

from __future__ import annotations
import argparse
import time
from typing import Callable, Dict, Iterable, List, Tuple

import numpy as np

try:
    from numba import njit
    NUMBA = True
except Exception:
    NUMBA = False
    njit = lambda *a, **k: (lambda f: f)  # no-op fallback


# ----------------------------
# Kernels (Numba-compiled)
# ----------------------------
if NUMBA:
    @njit(cache=True, fastmath=False)
    def mm_row_outer_col_inner(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        # i -> j -> k  (commonly poor B locality)
        n = A.shape[0]
        C = np.zeros((n, n), dtype=A.dtype)
        for i in range(n):
            for j in range(n):
                s = 0.0
                for k in range(n):
                    s += A[i, k] * B[k, j]
                C[i, j] = s
        return C

    @njit(cache=True, fastmath=False)
    def mm_row_outer_k_inner(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        # i -> k -> j  (good B[j] spatial locality; reuses A[i, k] across j)
        n = A.shape[0]
        C = np.zeros((n, n), dtype=A.dtype)
        for i in range(n):
            for k in range(n):
                aik = A[i, k]
                for j in range(n):
                    C[i, j] += aik * B[k, j]
        return C

    @njit(cache=True, fastmath=False)
    def mm_k_outer_col_inner(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        # k -> i -> j  (also good B locality with reuse of A[i, k])
        n = A.shape[0]
        C = np.zeros((n, n), dtype=A.dtype)
        for k in range(n):
            for i in range(n):
                aik = A[i, k]
                for j in range(n):
                    C[i, j] += aik * B[k, j]
        return C

    @njit(cache=True, fastmath=False)
    def mm_blocked_tiled(A: np.ndarray, B: np.ndarray, tile: int) -> np.ndarray:
        # Blocked i/k/j traversal
        n = A.shape[0]
        C = np.zeros((n, n), dtype=A.dtype)
        for ii in range(0, n, tile):
            for kk in range(0, n, tile):
                for jj in range(0, n, tile):
                    i_max = min(ii + tile, n)
                    k_max = min(kk + tile, n)
                    j_max = min(jj + tile, n)
                    for i in range(ii, i_max):
                        for k in range(kk, k_max):
                            aik = A[i, k]
                            for j in range(jj, j_max):
                                C[i, j] += aik * B[k, j]
        return C
else:
    # Scalar fallbacks (slow) so the script still runs without Numba.
    def mm_row_outer_col_inner(A, B):
        n = A.shape[0]
        C = np.zeros((n, n), dtype=A.dtype)
        for i in range(n):
            for j in range(n):
                s = 0.0
                for k in range(n):
                    s += A[i, k] * B[k, j]
                C[i, j] = s
        return C

    def mm_row_outer_k_inner(A, B):
        n = A.shape[0]
        C = np.zeros((n, n), dtype=A.dtype)
        for i in range(n):
            for k in range(n):
                aik = A[i, k]
                for j in range(n):
                    C[i, j] += aik * B[k, j]
        return C

    def mm_k_outer_col_inner(A, B):
        n = A.shape[0]
        C = np.zeros((n, n), dtype=A.dtype)
        for k in range(n):
            for i in range(n):
                aik = A[i, k]
                for j in range(n):
                    C[i, j] += aik * B[k, j]
        return C

    def mm_blocked_tiled(A, B, tile: int):
        n = A.shape[0]
        C = np.zeros((n, n), dtype=A.dtype)
        for ii in range(0, n, tile):
            for kk in range(0, n, tile):
                for jj in range(0, n, tile):
                    i_max = min(ii + tile, n)
                    k_max = min(kk + tile, n)
                    j_max = min(jj + tile, n)
                    for i in range(ii, i_max):
                        for k in range(kk, k_max):
                            aik = A[i, k]
                            for j in range(jj, j_max):
                                C[i, j] += aik * B[k, j]
        return C


# ----------------------------
# Benchmark helpers
# ----------------------------
def best_of(fn: Callable[[], np.ndarray], repeat: int) -> Tuple[float, np.ndarray]:
    best = float("inf")
    out = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        dt = time.perf_counter() - t0
        if dt < best:
            best = dt
    return best, out


def build_kernels() -> Dict[str, Callable[..., np.ndarray]]:
    return {
        "row_outer_col_inner": mm_row_outer_col_inner,
        "row_outer_k_inner": mm_row_outer_k_inner,
        "k_outer_col_inner": mm_k_outer_col_inner,
        "blocked_tiled": mm_blocked_tiled,  # requires 'tile' arg
    }

def run(n: int, repeat: int, strategies: Iterable[str], tiles: Iterable[int], verify: bool) -> None:
    rng = np.random.default_rng(0)
    A = rng.standard_normal((n, n), dtype=np.float64)
    B = rng.standard_normal((n, n), dtype=np.float64)
    kernels = build_kernels()

    # Warm-up JIT
    kernels["row_outer_k_inner"](A, B)

    C_ref = A @ B if verify else None
    results: List[Tuple[str, float]] = []

    for name in strategies:
        if name == "blocked_tiled":
            continue
        t, C = best_of(lambda: kernels[name](A, B), repeat)
        if verify:
            err = float(np.max(np.abs(C - C_ref)))
            print(f"[verify] {name}: max |Δ| vs NumPy = {err:.3e}")
        results.append((name, t))

    for tile in tiles:
        t, C = best_of(lambda: kernels["blocked_tiled"](A, B, tile), repeat)
        if verify:
            err = float(np.max(np.abs(C - C_ref)))
            print(f"[verify] blocked_tiled[{tile}]: max |Δ| vs NumPy = {err:.3e}")
        results.append((f"blocked_tiled[{tile}]", t))

    print(f"\n=== Results (n={n}, repeat={repeat}) ===")
    # Use row_outer_col_inner as the default baseline if present, else the first
    baseline = next((t for name, t in results if name == "row_outer_col_inner"), results[0][1])
    for name, t in results:
        speed = baseline / t
        print(f"{name:>24s}: {t:8.4f} s   speedup vs row_outer_col_inner: {speed:6.2f}x")

    print("\nNote: 'row_outer_k_inner' and 'k_outer_col_inner' improve B's spatial locality.")
    print("      'blocked_tiled' tends to help at larger n or with threading/SIMD; tune tile to L1/L2 cache.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cache-aware locality demo for matrix multiply (Numba)")
    p.add_argument("--n", type=int, default=384, help="matrix size (n x n)")
    p.add_argument("--repeat", type=int, default=3, help="best-of repeats")
    p.add_argument("--strategies", nargs="*", default=[
        "row_outer_col_inner", "row_outer_k_inner", "k_outer_col_inner"
    ], help="subset of: row_outer_col_inner row_outer_k_inner k_outer_col_inner blocked_tiled")
    p.add_argument("--tiles", nargs="*", type=int, default=[], help="tile sizes if 'blocked_tiled' used")
    p.add_argument("--verify", action="store_true", help="check vs NumPy matmul")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(n=args.n, repeat=args.repeat, strategies=args.strategies, tiles=args.tiles, verify=args.verify)
