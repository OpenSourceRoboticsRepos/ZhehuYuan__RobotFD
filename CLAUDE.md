# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

RobotFD (IROS 2026, DOI 10.1109/IROS61738.2026.11776716): continuous Fréchet distance (FD) between two polygonal paths on one NVIDIA GPU. About 2500 lines of C++/CUDA; no tests, no sample data, no licence file. The code layout follows Frechet-CUDA (https://github.com/StefanMeintrup/Frechet-CUDA).

## Build and run

```bash
make                                 # the Makefile has -I/-L paths of the authors' machine; if CUDA is elsewhere set
                                     # CPATH=<cuda>/include LIBRARY_PATH=<cuda>/lib64 (no edit needed). Needs boost chrono headers.
./fd a.txt b.txt 3                   # comma-separated points, one per line; dims 2 or 3
./fd a.txt b.txt 3 1                 # undocumented 4th argument: force the low-memory ("oversize") decider
```

## Architecture

- `src/main.cpp`: loads the paths (consecutive duplicates are dropped by `include/txtReader.hpp`), puts the shorter one first, calls `compute_distance_parallel` (`src/compute_distance_wrapper.cpp`, precision `FLT_EPSILON`, absolute).
- `src/frechet.cpp` `distance_cuda`: discrete FD as upper bound and VE-FD as lower bound (`Bound_call_gpu`), then bisection with a GPU decider. There is no CPU method.
- `src/intersection_algorithm_in_parallel.cu`: kernels `DFD`, `VEFD` (dynamic programming over anti-diagonals, blocks chained by `marker` counters and ring buffers), and two deciders: `interval_calculation` + `reachability` (stores 32 bytes for each of about (m-1)(m+n) entries) or `reachable` (on the fly, linear memory), chosen by free GPU memory.

Points to know:
- `VEFD`, top edge: the local array `d` is read but never filled. With CUDA 12.3 the top-edge weight then drops out: the kernel returns the README recurrence without `w_top`, a valid but looser lower bound. The final FD is still right; the bisection needs more iterations. `docker/patches/vefd_top_edge.patch` fills it.
- `curve1_size * curve2_size > 10000` is an `int` product; it overflows for paths longer than about 46 000 vertices and can skip VE-FD (same patch).
- `free_memory()` frees the interval arrays only when `oversize` is set (inverted test), so repeated `compute_distance_parallel` calls in one process leak GPU memory.
- The CLI prints `LB` (VE-FD), `UB` (discrete FD), `Result` (FD) and times; it returns 0 also after a CUDA error message.

## Docker

`Dockerfile` (usage in its header): Ubuntu 22.04 + CUDA 12.3 compiler from NVIDIA's apt repository, multi-stage. It builds `fd` (unmodified), `fd_fixed` (patched), `fdref` (own CPU reference for discrete FD, VE-FD and exact FD) and Frechet-CUDA for the speed comparison.
`docker/demo/run_demo.py --parts generated,nclt,speed,scale,full`; the NCLT parts need `docker/fetch_nclt.sh <folder>` mounted at `/data`. A GPU is required.
