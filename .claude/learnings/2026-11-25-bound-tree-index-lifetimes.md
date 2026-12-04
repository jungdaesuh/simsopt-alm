---
date: 2026-11-25
problem: Bounded pair tiles still allowed unbounded index retention or repeated large index construction.
tags: [geometry, spatial-index, performance, memory]
---

# Give each spatial index the lifetime of the tiles that reuse it

## Problem

The smooth sampled distance calculation uses a spatial tree to find nearby point pairs. Capping the number of pairs per tile controls the distance arrays. Tree indexes have a separate lifetime and cost.

## Dead ends

`itertools.product` pooled the tile generators eagerly. The public sparse path for two sets of 32,768 points peaked at 31.7 MB in `tracemalloc`. Replacing the product with lazy row-first loops lowered that peak to 2.37 MB. A separate test with 128 coil points and 65,536 surface points then exposed 256 large tree builds and a fivefold slowdown relative to the dense reference.

## Working approach

Visit the wider column tiles in the outer loop and build each column index once. Create row tiles lazily as each column needs them. The large-surface case builds two column indexes, and the memory probe stays near 2.37 MB. Both tests require the public dispatcher to use the sparse path.

## Why it worked

The expensive index stays live until its last consumer finishes. At each visit, pair scratch and current tile indexes have independent bounds. The sampled minimum is recomputed with the same distance arithmetic as the dense path.

## Reusable rule

When introducing pair tiles, count expensive index constructions on a workload with multiple column tiles and profile peak memory on a workload with many row tiles. Require both tests to exercise the optimized public path. The regression tests use 128-by-65,536 points to limit construction to two large tile indexes and 32,768-by-32,768 points to limit tracked peak memory to 16 MiB.

## Pointers

- `src/simsopt_alm/signed_constraints.py`, `_pair_tiles` and `_sparse_pair_distance`.
- `tests/test_signed_constraints.py`, `test_large_surface_tiles_are_indexed_once` and `test_many_sparse_tiles_do_not_retain_their_trees`.
