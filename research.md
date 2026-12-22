# Research: precompiled sm75 wheels for GenRecon CUDA extensions

## User Request (verbatim)
bitch find precompiled wheels for sm75

## Interpreted Goal / Deliverable / Constraints
- Goal: find precompiled Python wheels for the CUDA extensions that `uv sync` currently compiles, usable on sm75 (Colab T4).
- Deliverable: which packages have usable wheels, exact URLs/versions, and which still have no wheel.
- Constraints: GPU sm75; current stack Python 3.12, torch 2.10.0+cu130, Linux x86_64 Colab.
- Depth: exact wheel filenames, CUDA/torch/python tags, GPU arch coverage.
- Unknowns: whether wheels exist for CUDA 13 / torch 2.10; whether fat binaries include sm75.

## Assumptions (gap-fills)
- ASSUMPTION: user wants wheels for nvdiffrast, nvdiffrec-render, cumesh, flex-gemm, o-voxel, and flash-attn on sm75.
- ASSUMPTION: a wheel is usable only if it matches Python 3.12 and can load on CUDA 13 / torch 2.10, or the stack can be changed to match the wheel.
- ASSUMPTION: fat binaries that include sm_75 count as sm75 wheels even if they also include newer archs.

## Seed Keywords
sm75, T4, Turing, precompiled wheel, nvdiffrast, nvdiffrec, renderutils, cumesh, flexgemm, flex-gemm, o-voxel, flash-attn, torch 2.10, cu130, cp312, TRELLIS, JeffreyXiang

## Keyword Combinations
- nvdiffrast wheel sm75 / cp312 / cu130
- cumesh wheel release github JeffreyXiang
- flexgemm wheel release
- o-voxel wheel TRELLIS.2
- nvdiffrec renderutils wheel
- flash-attn sm75 wheel CUDA 13
- TRELLIS.2 prebuilt wheels colab T4
- nvdiffrast pypi wheel linux

## Branches
### Branch 1: PozzettiAndrea/cuda-wheels
- Query / keywords: cuda-wheels torch 2.10 cp312 cu130 cu128 cu126
- Sources checked: https://pozzettiandrea.github.io/cuda-wheels/ and downloaded wheels
- Findings: cu130 torch2.10 cp312 cubins are SM [80, 86, 89, 90, 100, 120]. cu126 cubins are SM [70, 75, 80, 86, 89, 90]. cu128 cubins are SM [70, 75, 80, 86, 89, 90, 100, 120]. nvdiffrec wheels ship only the `_C` extension, not `light.py`.
- Relevance score (0-5): 5
- Verdict: KEEP
- Reason: only published fat wheels found with verified sm75 cubins for cumesh, flex_gemm, and o_voxel.

### Branch 2: MiroPsota nvdiffrast
- Query / keywords: MiroPsota nvdiffrast pt2.10.0cu130 cp312
- Sources checked: https://miropsota.github.io/torch_packages_builder/nvdiffrast/ and downloaded wheel
- Findings: `nvdiffrast-0.4.0+253ac4fpt2.10.0cu130-cp312-cp312-linux_x86_64.whl` cubins SM [75, 80, 86, 90, 100, 120]. Commit 253ac4f matches GenRecon lock.
- Relevance score (0-5): 5
- Verdict: KEEP
- Reason: only verified sm75 nvdiffrast wheel for the current CUDA 13 / torch 2.10 stack.

### Branch 3: JeffreyXiang Space_Wheels_260520
- Findings: complete cp312 packages, cubins SM [90] only.
- Relevance score (0-5): 1
- Verdict: ELIMINATED
- Reason: no sm75 cubin.

### Branch 4: LDYang / TRELLIS.2 rtxpro6000 and Thelocallab linux wheels
- Findings: complete packages; inspected nvdiffrec/nvdiffrast/flex/o_voxel cubins SM [120].
- Relevance score (0-5): 0
- Verdict: ELIMINATED
- Reason: Blackwell-only.

### Branch 5: flash-attn
- Findings: official FA2 2.8.3 README says Turing support is not available. nopesadly claims a T4 wheel for torch 2.10+cu128; binary not inspected.
- Relevance score (0-5): 2
- Verdict: ELIMINATED as a verified T4 solution
- Reason: official FA2 does not support sm75; community T4 wheel unverified.

## Eliminated Log (what, why)
- Pozzetti cu130 torch2.10 wheels: no sm75 cubin.
- JeffreyXiang Space_Wheels_260520: sm90 only.
- LDYang rtxpro6000 / Thelocallab linux: sm120 only.
- Pozzetti nvdiffrec wheels: sm75 cubin present, Python package files missing.
- Official flash-attn 2.8.3: FA2 does not support Turing.

## Verified Sources
- Downloaded and parsed cubins from Pozzetti cu126/cu128/cu130 wheels, MiroPsota nvdiffrast cu130, JeffreyXiang 260520 nvdiffrec, LDYang nvdiffrec, Thelocallab linux wheels.
- FA2 v2.8.3 README: Turing support not available.
- GenRecon lock: nvdiffrast v0.4.0 commit 253ac4f; torch 2.10.0+cu130; Python 3.12.

## Final Report
Current stack (Python 3.12, torch 2.10 CUDA 13, T4/sm75):
- nvdiffrast: usable sm75 wheel exists from MiroPsota.
- cumesh, flex-gemm, o-voxel: no verified sm75 wheel for CUDA 13. Verified sm75 wheels exist for CUDA 12.8 / torch 2.10 from PozzettiAndrea.
- nvdiffrec-render: no complete sm75 wheel. Pozzetti sm75 wheel is missing `light.py` and the rest of the Python package.
- flash-attn: no verified official T4 wheel. Keep SDPA.

To use the Pozzetti sm75 set, torch/torchvision must switch to cu128 (or cu126). Those wheels are third-party and some source pins differ from GenRecon.
