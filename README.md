# HPC Optimization Demo — Cache-Aware Matrix Multiply (Numba)

This mini-project demonstrates a **data locality optimization** technique that commonly appears in High-Performance Computing (HPC): rewriting loops to improve cache behavior and, optionally, **tiling (blocking)** to increase reuse of data in the CPU caches.

The script benchmarks three clearly named loop strategies:
- **row_outer_col_inner** — outer loop over rows of `A` and inner loop over columns of `B` (baseline; typically weaker cache locality for `B`)
- **row_outer_k_inner** — iterates the shared dimension `k` inside the row loop and reuses `A[i, k]` across all columns of `B` (better `B` cache locality)
- **k_outer_col_inner** — outer loop over `k`, then rows `i`, inner over columns `j` (similar reuse properties)
- **blocked_tiled** — an **i/k/j** blocked (tiled) traversal with a user-controlled tile size (e.g., 32/64/128)

> The goal is to make the impact of **data layout and access order** visible with a small, explainable example. On many machines, “row_outer_k_inner” or “k_outer_col_inner” significantly outperform the baseline. “blocked_tiled” can help further at larger sizes or when combined with threading/SIMD.

---

---

## Run the test

```bash
# Baseline comparison of loop strategies with correctness check
python hpc_analysis.py  --n 512 --repeat 3 --verify

# Try blocking/tiling with multiple tile sizes
python hpc_analysis.py  --n 1024 --repeat 3 --strategies row_outer_k_inner --tiles 32 64 128 --verify
```

Command-line options:
```
--n <int>             Matrix dimension (n x n). Default: 384
--repeat <int>        Best-of N runs. Default: 3
--strategies ...      Subset of: row_outer_col_inner row_outer_k_inner k_outer_col_inner blocked_tiled
--tiles ...           Tile sizes if 'blocked_tiled' is included
--verify              Check results against NumPy (A @ B)
```

---

## Example Output

```
[verify] row_outer_col_inner: max |Δ| vs NumPy = 1.65e-12
[verify] row_outer_k_inner:   max |Δ| vs NumPy = 1.59e-12
[verify] k_outer_col_inner:   max |Δ| vs NumPy = 1.59e-12
[verify] blocked_tiled[64]:   max |Δ| vs NumPy = 1.61e-12

=== Results (n=512, repeat=3) ===
        row_outer_col_inner:   0.3105 s   speedup vs row_outer_col_inner:   1.00x
          row_outer_k_inner:   0.0894 s   speedup vs row_outer_col_inner:   3.47x
            k_outer_col_inner: 0.0941 s   speedup vs row_outer_col_inner:   3.30x
           blocked_tiled[64]:  0.0817 s   speedup vs row_outer_col_inner:   3.80x

Note: 'row_outer_k_inner' and 'k_outer_col_inner' improve B's spatial locality.
      'blocked_tiled' tends to help at larger n or with threading/SIMD; tune tile to L1/L2 cache.
```

*(Your timings will vary by CPU, Python/Numba versions, and BLAS libraries.)*

---

## Interpreting Results

- **row_outer_col_inner** is a straightforward triple loop and serves as the **baseline**. In row-major memory, it tends to access `B[k, j]` with a stride that can **hurt spatial locality**.
- **row_outer_k_inner** and **k_outer_col_inner** keep `j` as the **innermost** loop and reuse `A[i, k]` across many `j`, so accesses to `B[k, j]` traverse contiguous memory (better prefetch, fewer cache misses).
- **blocked_tiled** partitions the problem so that sub-blocks of `A` and `B` fit in cache. The benefit depends on tile size, matrix size, and hardware caches. For small `n`, overhead of extra loops can offset the gains; for larger `n`, tiling often wins, especially with parallelism or SIMD.
