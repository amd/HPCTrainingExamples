#!/usr/bin/env bash
# Shared settings for the rocBudAI-over-vLLM package. Serves Muse-Spark-Open by
# default, or Mistral Large 4 (Le Chonk) with VARIANT=lechonk. Source first:
#   source ./config.sh
# Every value is overridable: export it before sourcing to change it.

# Model to serve: muse (default, Muse-Spark-Open) or lechonk (Mistral Large 4).
# Selects the per-model defaults below and the rocbudai/<variant> module leaf.
export VARIANT="${VARIANT:-muse}"
export RBAI_VARIANT="${RBAI_VARIANT:-${VARIANT}}"   # passed through to the serve helper

# Model / hardware / cluster modules. SERVED_NAME = agent-facing name opencode
# sends (--served-model-name); MODEL_HF is the HF checkpoint downloaded + served.
case "${VARIANT}" in
  muse)
    export SERVED_NAME="${SERVED_NAME:-musespark}"
    # AMD-default Quark MXFP4 export. FP8: amd/Muse-Spark-Open-816B-A42B-Quark-PTPC-FP8;
    # BF16: meta-models/Muse-Spark-Open-816B-A42B.
    export MODEL_HF="${MODEL_HF:-amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4}"
    export DSPARK_MODEL="${DSPARK_MODEL:-Inferact/Muse-Spark-Open-DSpark}"  # speculative-decoding draft
    # Engine: the Muse-Spark-Open merge commit (vllm#61879).
    _DEF_VLLM_MODULE="vllm/0.32.1-pt2.14.1"
    _DEF_VLLM_BUILD_REF="0f6b26191064384aa35060c87f4ed570c7875e66"
    _DEF_VLLM_BUILD_VERSION="0.32.1"
    _DEF_AITER_TAG="v0.1.25"
    _DEF_SERVE_TEST_TIME="00:50:00"
    ;;
  lechonk)
    export SERVED_NAME="${SERVED_NAME:-lechonk}"
    # FP8 checkpoint (the serve helper re-quantizes experts to MXFP4 at load); the
    # NVFP4 export is NVIDIA-only. AMD Quark MXFP4: amd/Mistral-Large-4-1T-A52B-Quark-MXFP4.
    export MODEL_HF="${MODEL_HF:-mistralai/Mistral-Large-4-1T-A52B}"
    export DSPARK_MODEL="${DSPARK_MODEL:-}"   # drafter is bundled in the checkpoint
    # Engine: a main commit past the ML4 merge (vllm#64534) that has the ROCm fix
    # (vllm#67984); the merge commit itself fails on ROCm.
    _DEF_VLLM_MODULE="vllm/0.34.0-pt2.14.1"
    _DEF_VLLM_BUILD_REF="fd2b7ac40fba94906ad44c84b6a51e77c9fae8a8"
    _DEF_VLLM_BUILD_VERSION="0.34.0"
    _DEF_AITER_TAG="v0.1.29"
    _DEF_SERVE_TEST_TIME="01:30:00"   # model load takes ~30 min
    ;;
  *) echo "config.sh: unknown VARIANT='${VARIANT}' (use muse|lechonk)" >&2
     return 1 2>/dev/null || exit 1 ;;
esac

export ROCM_MODULE="${ROCM_MODULE:-rocm/7.2.2}"
export VLLM_MODULE="${VLLM_MODULE:-${_DEF_VLLM_MODULE}}"      # built by 2-build-engine.sh
export SLURM_PARTITION="${SLURM_PARTITION:-mi355x}"
export GPU_GRES="${GPU_GRES:-gpu:amd_instinct_mi355_oam:8}"    # 8 GPUs = TP8
export SERVE_TEST_TIME="${SERVE_TEST_TIME:-${_DEF_SERVE_TEST_TIME}}"  # 3-run-serve-test.sh wall time

# AITER ref built from source into the vLLM module (vllm_setup.sh --aiter-ref).
export AITER_RELEASE_TAG="${AITER_RELEASE_TAG:-${_DEF_AITER_TAG}}"

# ── Build the engine from source (2-build-engine.sh) ──────────────────────────
# vLLM (+ AITER) is built from source at the pinned commit with HPCTrainingDock's
# vllm_setup.sh (no container), against a `pytorch` Lmod module, emitting the
# `vllm/<token>` module (VLLM_MODULE above) the serve command loads.
export GFX_ARCH="${GFX_ARCH:-gfx950}"                           # compile target (MI355X = gfx950)
# pytorch Lmod module vLLM links against; MUST provide torch 2.14 (build pins it).
# Build one first (HPCTrainingDock pytorch_setup.sh) if your site lacks it.
export PYTORCH_MODULE="${PYTORCH_MODULE:-pytorch/2.14.1}"
# vLLM ref to build (branch/tag/SHA).
export VLLM_BUILD_REF="${VLLM_BUILD_REF:-${_DEF_VLLM_BUILD_REF}}"
export VLLM_REPO="${VLLM_REPO:-https://github.com/vllm-project/vllm.git}"
# Version label for the build. Required: vllm_setup.sh's torch->vLLM auto-derive
# gate tops out below torch 2.14. Also labels the module (vllm/<ver>-pt<ptver>)
# and seeds setuptools-scm; not a git ref.
export VLLM_BUILD_VERSION="${VLLM_BUILD_VERSION:-${_DEF_VLLM_BUILD_VERSION}}"
# AMD builder: ROCm compile workarounds + AITER-from-source + pytorch ABI pinning.
export VLLM_SETUP_URL="${VLLM_SETUP_URL:-https://raw.githubusercontent.com/amd/HPCTrainingDock/main/extras/scripts/vllm_setup.sh}"

# Shared, world-readable install reused by everyone. One root; the rest derive
# from it. Point SHARE_ROOT at your own published install to use a different one.
export SHARE_ROOT="${SHARE_ROOT:-/shared/${USER}}"

# Serve command. Prefer a copy bundled next to this config (portable kit for
# another system); otherwise use the one blessed command from the shared install.
_cfg_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -x "${_cfg_dir}/rocbudai-serve-vllm.sh" ]]; then
    export SERVE="${SERVE:-${_cfg_dir}/rocbudai-serve-vllm.sh}"
else
    export SERVE="${SERVE:-${SHARE_ROOT}/opt/rocbudai/${VARIANT}/bin/rocbudai-serve-vllm}"
fi
unset _cfg_dir
unset _DEF_VLLM_MODULE _DEF_VLLM_BUILD_REF _DEF_VLLM_BUILD_VERSION _DEF_AITER_TAG _DEF_SERVE_TEST_TIME
export HF_HOME="${HF_HOME:-${SHARE_ROOT}/hf-cache}"           # weights cache (Muse MXFP4 ~510 GB; size varies by model)
# Lmod root the serve command `module use`s; builder drops vllm/<token> under it.
export VLLM_MODULEPATH="${VLLM_MODULEPATH:-${SHARE_ROOT}/modulefiles}"
export VLLM_BUILD_PREFIX="${VLLM_BUILD_PREFIX:-${SHARE_ROOT}/opt}"  # source-build outputs

# Your per-user work dir (logs, and your own build if you reproduce). On /shared
# so compute nodes can read it. Always keyed to $USER, never hard-coded.
export BASE="${BASE:-/shared/${USER}/rocbudai-${VARIANT}}"
export LOGDIR="${LOGDIR:-${BASE}/logs}"
# NB: sourcing this file only sets variables. The scripts that write create
# ${LOGDIR} themselves, so merely inspecting config is side-effect free.
