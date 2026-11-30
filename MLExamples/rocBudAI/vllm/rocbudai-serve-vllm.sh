#!/usr/bin/env bash
# rocbudai-serve-vllm — bring up the selected model on the local MI355X node via
# mainline vLLM (OpenAI-compatible), serving on 0.0.0.0:8000 so
# `module load rocbudai` (ROCBUDAI_BACKEND=vllm) talks to it.
#
# RBAI_VARIANT selects the model and its defaults below: muse (default,
# Muse-Spark-Open) or lechonk (Mistral Large 4). Every value is overridable.
#
# Run this INSIDE your own exclusive MI355X allocation, e.g.:
#   salloc -p mi355x --exclusive --gres=gpu:amd_instinct_mi355_oam:8 --mem=0 -t 2:00:00
#   rocbudai-serve-vllm                 # foreground (Ctrl-C to stop)
#   rocbudai-serve-vllm &               # background, then: module load rocbudai
#
# Engine: a model-capable vLLM built FROM SOURCE and exposed as an Lmod module
# (2-build-engine.sh; VLLM_MODULE), with the AMD AITER kernel library for
# attention + (for MXFP4 checkpoints) MXFP4 MoE. No container. Weights come from a
# shared, world-readable HF cache (downloaded once).
#
# Tunables (env):
#   RBAI_VARIANT      muse (default) | lechonk
#   RBAI_MODEL        HF checkpoint to serve (variant default below)
#   RBAI_SERVED_NAME  agent-facing model id (variant default below)
#   RBAI_PORT         (default 8000)
#   RBAI_HOST         bind address (default 0.0.0.0; 127.0.0.1 for local-only)
#   RBAI_TP           tensor-parallel degree (default 8 = whole node)
#   RBAI_EP           expert parallel: 1 for throughput >32 concurrent, 0 for lowest latency (default 0)
#   RBAI_DSPARK       DSpark speculative decoding 1/0 (muse 1; lechonk 0)
#   RBAI_DSPARK_MODEL draft model (muse Inferact/Muse-Spark-Open-DSpark; lechonk: bundled, empty)
#   RBAI_ATTN_BACKEND vLLM --attention-backend (muse ROCM_AITER_FA; lechonk empty = vLLM picks)
#   RBAI_MAXLEN       --max-model-len (default 131072)
#   RBAI_MAXSEQS      --max-num-seqs (default 8; raise with lower context)
#   RBAI_GPU_UTIL     --gpu-memory-utilization (default 0.90)
#   RBAI_REASONING_EFFORT muse server-wide default minimal|low|medium|high|xhigh (default high);
#                     lechonk keeps the model's own default (high)
#   RBAI_REASONING_PARSER / RBAI_TOOL_PARSER vLLM parsers (variant default below)
#   RBAI_USE_AITER    AITER kernels on (default 1; both variants require them)
#   RBAI_HF_HOME      weights cache (default /shared/$USER/hf-cache)
#   VLLM_MODULE       model-capable vLLM Lmod module built by 2-build-engine.sh
#                     (muse vllm/0.32.1-pt2.14.1; lechonk vllm/0.34.0-pt2.14.1)
#   VLLM_MODULEPATH   dir to 'module use' so VLLM_MODULE resolves
#                     (default /shared/$USER/modulefiles)
#   RBAI_EXTRA        extra args appended to the server command
set -euo pipefail

RBAI_VARIANT="${RBAI_VARIANT:-muse}"

# ── Per-variant model defaults ────────────────────────────────────────────────
case "${RBAI_VARIANT}" in
    muse)
        _DEF_MODEL="amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4"
        _DEF_SERVED="musespark"
        _DEF_DSPARK="1"; _DEF_DSPARK_MODEL="Inferact/Muse-Spark-Open-DSpark"
        _DEF_REASONING_PARSER="muse"; _DEF_TOOL_PARSER="muse"
        _DEF_REASONING_EFFORT="high"     # muse: minimal|low|medium|high|xhigh (template default medium)
        _DEF_USE_AITER="1"               # Muse MXFP4 MoE REQUIRES AITER's MXFP4 kernels
        _DEF_ATTN_BACKEND="ROCM_AITER_FA"
        _DEF_VLLM_MODULE="vllm/0.32.1-pt2.14.1"
        ;;
    lechonk)
        # FP8 checkpoint; routed experts are re-quantized to MXFP4 at load (env below).
        _DEF_MODEL="mistralai/Mistral-Large-4-1T-A52B"
        _DEF_SERVED="lechonk"
        # Bundled drafter; DSpark at TP8 is not validated on ROCm (use RBAI_TP=4 RBAI_DSPARK=1).
        _DEF_DSPARK="0"; _DEF_DSPARK_MODEL=""
        _DEF_REASONING_PARSER="mistral"; _DEF_TOOL_PARSER="mistral"
        _DEF_REASONING_EFFORT=""         # not injected; the model defaults to high
        _DEF_USE_AITER="1"               # sparse MLA, indexer and MoE run on AITER
        _DEF_ATTN_BACKEND=""             # let vLLM pick its sparse MLA backend
        _DEF_VLLM_MODULE="vllm/0.34.0-pt2.14.1"
        ;;
    *) echo "[serve-vllm] ERROR: unknown RBAI_VARIANT='${RBAI_VARIANT}' (use muse|lechonk)" >&2; exit 2 ;;
esac

RBAI_MODEL="${RBAI_MODEL:-${_DEF_MODEL}}"
RBAI_SERVED_NAME="${RBAI_SERVED_NAME:-${_DEF_SERVED}}"
RBAI_PORT="${RBAI_PORT:-8000}"
# Bind on all interfaces so the agent (rocBudAI TUI) can reach this server from
# the LOGIN node — the agent must NOT run on this compute node or it contends
# for CPU with the model. Set RBAI_HOST=127.0.0.1 to restrict to local-only.
RBAI_HOST="${RBAI_HOST:-0.0.0.0}"
RBAI_TP="${RBAI_TP:-8}"
RBAI_EP="${RBAI_EP:-0}"
RBAI_DSPARK="${RBAI_DSPARK:-${_DEF_DSPARK}}"
RBAI_DSPARK_MODEL="${RBAI_DSPARK_MODEL:-${_DEF_DSPARK_MODEL}}"
# 131072 (not the AMD muse recipe's 32768) so the ~28k-token rocBudAI persona leaves
# working room; the Muse MXFP4 variant is validated up to 1048576 at low --max-num-seqs.
RBAI_MAXLEN="${RBAI_MAXLEN:-131072}"
RBAI_MAXSEQS="${RBAI_MAXSEQS:-8}"
RBAI_GPU_UTIL="${RBAI_GPU_UTIL:-0.90}"
# Muse pins reasoning_effort server-wide for quality with faster turnaround (a
# client's own reasoning_effort still wins per request). See README "Turnaround".
RBAI_REASONING_EFFORT="${RBAI_REASONING_EFFORT:-${_DEF_REASONING_EFFORT}}"
RBAI_REASONING_PARSER="${RBAI_REASONING_PARSER:-${_DEF_REASONING_PARSER}}"
RBAI_TOOL_PARSER="${RBAI_TOOL_PARSER:-${_DEF_TOOL_PARSER}}"
RBAI_USE_AITER="${RBAI_USE_AITER:-${_DEF_USE_AITER}}"
RBAI_HF_HOME="${RBAI_HF_HOME:-/shared/${USER}/hf-cache}"
# Empty lets vLLM pick the attention backend.
RBAI_ATTN_BACKEND="${RBAI_ATTN_BACKEND-${_DEF_ATTN_BACKEND}}"
RBAI_EXTRA="${RBAI_EXTRA:-}"

ROCM_MODULE="${ROCM_MODULE:-rocm/7.2.2}"
# model-capable vLLM module built from source (2-build-engine.sh), and the Lmod
# root to `module use` so it resolves. Bare (not RBAI_-prefixed) to match the
# sibling atom recipe's VLLM_MODULE and this kit's config.sh.
VLLM_MODULE="${VLLM_MODULE:-${_DEF_VLLM_MODULE}}"
VLLM_MODULEPATH="${VLLM_MODULEPATH:-/shared/${USER}/modulefiles}"

say() { echo "[serve-vllm] $*" >&2; }

# Must run on an MI355X GPU compute node, never a login node. A login node has no
# AMD GPUs, so vLLM/ROCm can't start and the run fails cryptically. The absence of
# the ROCm device nodes is the reliable signal — catch it and fail loudly.
if [[ ! -e /dev/kfd ]] || ! compgen -G "/dev/dri/renderD*" >/dev/null 2>&1; then
    say "ERROR: no AMD GPU detected on $(hostname -s) — this looks like a login node."
    say "rocbudai-serve-vllm must run INSIDE an MI355X compute allocation. Grab a node,"
    say "then run it there:"
    say "  salloc -p mi355x --exclusive --gres=gpu:amd_instinct_mi355_oam:8 --mem=0 -t 2:00:00"
    say "  $(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
    exit 1
fi

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    say "WARNING: no SLURM_JOB_ID — run this inside an MI355X allocation:"
    say "  salloc -p mi355x --exclusive --gres=gpu:amd_instinct_mi355_oam:8 --mem=0 -t 2:00:00"
fi

# A frontier model needs (nearly) all of the node's RAM to stage weights on load.
# --exclusive alone does NOT necessarily grant memory (on many clusters it stays
# capped), so a worker gets OOM-killed on load. Read the real allocation and fail
# fast unless you used --mem=0 (whole node).
if [[ -n "${SLURM_JOB_ID:-}" ]] && command -v scontrol >/dev/null 2>&1; then
    _tomb() { local n="${1%[KMGT]}" u="${1##*[0-9]}"
        case "$u" in T) echo $((n*1024*1024));; G) echo $((n*1024));; K) echo $((n/1024));; *) echo "$n";; esac; }
    _alloc=$(scontrol show job "${SLURM_JOB_ID}" 2>/dev/null | grep -oE 'AllocTRES=[^ ]+' | head -1 | grep -oE 'mem=[0-9]+[KMGT]?' | cut -d= -f2)
    _nodemem=$(scontrol show node "$(hostname -s)" 2>/dev/null | grep -oE 'RealMemory=[0-9]+' | head -1 | cut -d= -f2)
    if [[ -n "${_alloc}" && -n "${_nodemem}" ]]; then
        _allocmb=$(_tomb "${_alloc}")
        if (( _allocmb * 100 < _nodemem * 80 )); then
            say "ERROR: only $((_allocmb/1024)) GB of the node's $((_nodemem/1024)) GB RAM is allocated — the model will OOM on load."
            say "Re-allocate with --mem=0 (all node memory):"
            say "  salloc -p mi355x --exclusive --gres=gpu:amd_instinct_mi355_oam:8 --mem=0 -t 2:00:00"
            exit 1
        fi
    fi
fi

# Lmod may not be initialised in a non-login shell (e.g. 'rocbudai-serve-vllm &').
if ! command -v module >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    [[ -f /etc/profile.d/lmod.sh ]] && source /etc/profile.d/lmod.sh
fi

# ROCm runtime (rocminfo/rocm-smi, libs) from the rocm module; the model-capable
# vLLM (and its bound torch-rocm + AITER) comes from the vLLM Lmod module built
# from source by 2-build-engine.sh. The vllm/<token> module prepends vLLM + its
# bound pytorch onto PYTHONPATH/PATH (and prereqs rocm). Load rocm first, then it.
say "loading module: ${ROCM_MODULE}"
module load "${ROCM_MODULE}"
if [[ -n "${VLLM_MODULEPATH}" ]]; then
    say "module use ${VLLM_MODULEPATH}"
    module use "${VLLM_MODULEPATH}"
fi
say "loading vLLM module: ${VLLM_MODULE}"
module load "${VLLM_MODULE}"
if ! command -v vllm >/dev/null 2>&1; then
    say "ERROR: 'vllm' not on PATH after loading ${VLLM_MODULE}."
    say "Build it first with ./2-build-engine.sh, and check VLLM_MODULEPATH"
    say "(${VLLM_MODULEPATH}) points at the modulefiles dir holding vllm/<token>."
    exit 1
fi

# Shared, world-readable weights cache; serve offline (no egress needed).
export HF_HOME="${RBAI_HF_HOME}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

# Per-user AITER JIT cache so users don't collide on a shared path.
export AITER_JIT_DIR="${AITER_JIT_DIR:-/tmp/${USER}/aiter-jit}"
mkdir -p "${AITER_JIT_DIR}"

# ROCm import-time workaround (see patches/vllm-rocm-symbol-promotion.patch).
# vLLM's env_override._maybe_promote_torch_symbols_for_rocm() dlopens
# libtorch_cpu.so with RTLD_GLOBAL (so rocprofiler-sdk can find
# rocprofiler_configure for GPU profiling). With this torch wheel that promotes
# libtorch's bundled LLVM symbols into the global scope, and Triton's libtriton.so
# then binds its LLVM against torch's copy and SEGV-faults on `import vllm`. We do
# not profile inside the server, so the patch gates that promotion behind this
# flag and the serve command turns it off. Keep both together.
export VLLM_NO_ROCM_SYMBOL_PROMOTION="${VLLM_NO_ROCM_SYMBOL_PROMOTION:-1}"

# AITER kernels (both variants need them; without them muse's MXFP4 MoE aborts).
# Driven from RBAI_USE_AITER because the vllm module sets VLLM_ROCM_USE_AITER=0.
export VLLM_ROCM_USE_AITER="${RBAI_USE_AITER}"
export VLLM_ROCM_USE_AITER_MOE="${RBAI_USE_AITER}"
if [[ "${RBAI_VARIANT}" == "muse" ]]; then
    export VLLM_ROCM_MUSE_MOE_REDUCE_DTYPE="${VLLM_ROCM_MUSE_MOE_REDUCE_DTYPE:-bf16}"
elif [[ "${RBAI_VARIANT}" == "lechonk" ]]; then
    # FP8 routed experts re-quantized to MXFP4 at load; AITER sparse MLA and all-reduce.
    export VLLM_FP8_MOE_REQUANT="${VLLM_FP8_MOE_REQUANT:-mxfp4}"
    export VLLM_FP8_MOE_REQUANT_ACT="${VLLM_FP8_MOE_REQUANT_ACT:-a8w4}"   # a8w4 (TP8) | a4w4 (TP4 specialized decode)
    export VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA="${VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA:-1}"
    export AITER_CUSTOM_AR_MAX_SIZE="${AITER_CUSTOM_AR_MAX_SIZE:-134217728}"
    # Load + requant + graph capture outlasts vLLM's 600 s ready timeout.
    export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-6000}"
fi
export VLLM_USE_BREAKABLE_CUDAGRAPH="${VLLM_USE_BREAKABLE_CUDAGRAPH:-1}"
# Python API-server frontend. vLLM's optional Rust frontend needs a `vllm-rs`
# binary that this from-source build does not produce (vllm_setup.sh does not run
# the setuptools-rust step), so enabling it aborts startup with FileNotFoundError.
# The Python frontend is the standard path; override to 1 only on a build that
# ships vllm-rs.
export VLLM_USE_RUST_FRONTEND="${VLLM_USE_RUST_FRONTEND:-0}"

# Load format: muse is an HF safetensors checkpoint, lechonk a native Mistral one.
case "${RBAI_VARIANT}" in
    lechonk) RBAI_FMT_ARG=(--tokenizer-mode mistral --config-format mistral --load-format mistral) ;;
    *)       RBAI_FMT_ARG=(--tokenizer-mode hf --config-format auto --load-format safetensors --generation-config vllm) ;;
esac

# Attention backend (optional; empty lets vLLM pick).
RBAI_ATTN_ARG=()
[[ -n "${RBAI_ATTN_BACKEND}" ]] && RBAI_ATTN_ARG=(--attention-backend "${RBAI_ATTN_BACKEND}")

# Expert parallel (throughput) vs plain TP (lowest single-request latency).
RBAI_EP_ARG=()
if [[ "${RBAI_EP}" == "1" || "${RBAI_EP,,}" == "true" ]]; then
    RBAI_EP_ARG=(--enable-expert-parallel)
fi

# DSpark speculative decoding. Muse loads a separate draft model and needs its
# short-query 3D attention schedule + KV layout (via env); lechonk's is bundled.
RBAI_SPEC_ARG=()
if [[ "${RBAI_DSPARK}" == "1" || "${RBAI_DSPARK,,}" == "true" ]]; then
    if [[ "${RBAI_VARIANT}" == "muse" ]]; then
        if [[ -z "${RBAI_DSPARK_MODEL}" ]]; then
            say "ERROR: RBAI_DSPARK=1 but RBAI_DSPARK_MODEL is empty — set a draft model or RBAI_DSPARK=0."
            exit 2
        fi
        export AITER_UNIFIED_ATTN_SHORT_QUERY_3D="${AITER_UNIFIED_ATTN_SHORT_QUERY_3D:-1}"
        export VLLM_KV_CACHE_LAYOUT="${VLLM_KV_CACHE_LAYOUT:-LBHNC}"
        RBAI_SPEC_ARG=(--speculative-config "{\"method\":\"dspark\",\"model\":\"${RBAI_DSPARK_MODEL}\",\"num_speculative_tokens\":7,\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"block\",\"enable_adaptive_verification\":false,\"attention_backend\":\"ROCM_AITER_FA\"}")
    else
        # The checkpoint fixes the draft depth at 3.
        RBAI_SPEC_ARG=(--speculative-config '{"method":"dspark","num_speculative_tokens":3}')
    fi
fi

# Server-wide default reasoning effort. Muse reads it as a chat-template kwarg (a
# client's own value still wins). Lechonk's mistral tokenizer bypasses the chat
# template, so it keeps the model default.
RBAI_EFFORT_ARG=()
if [[ "${RBAI_VARIANT}" == "muse" && -n "${RBAI_REASONING_EFFORT}" ]]; then
    RBAI_EFFORT_ARG=(--default-chat-template-kwargs "{\"reasoning_effort\": \"${RBAI_REASONING_EFFORT}\"}")
fi

# Variant-specific args: muse pins executor, dtype, attention and graph mode;
# lechonk passes only its load format and lets vLLM pick the rest.
RBAI_VARIANT_ARGS=("${RBAI_FMT_ARG[@]}" "${RBAI_ATTN_ARG[@]}")
if [[ "${RBAI_VARIANT}" == "muse" ]]; then
    RBAI_VARIANT_ARGS+=(
        --language-model-only --dtype bfloat16
        --distributed-executor-backend mp
        --max-num-batched-tokens 8192
        --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}'
        --no-enable-prefix-caching --enable-chunked-prefill
    )
fi

say "variant=${RBAI_VARIANT}  node=$(hostname)  model=${RBAI_MODEL}  served=${RBAI_SERVED_NAME}  tp=${RBAI_TP}  ep=${RBAI_EP}  dspark=${RBAI_DSPARK}"
say "port=${RBAI_PORT}  max_len=${RBAI_MAXLEN}  max_seqs=${RBAI_MAXSEQS}  reasoning=${RBAI_REASONING_EFFORT:-model default}  aiter=${RBAI_USE_AITER}"
say "HF_HOME=${HF_HOME}  AITER_JIT_DIR=${AITER_JIT_DIR}"
say "vllm=$(command -v vllm)  ($(vllm --version 2>/dev/null | head -1))"
say "starting vLLM — first load of ${RBAI_MODEL} + graph capture takes several minutes."
say "wait for: 'Application startup complete' / 'Uvicorn running on http://${RBAI_HOST}:${RBAI_PORT}'"
say "then, ON THE LOGIN NODE, point the agent here and launch it:"
say "    export ROCBUDAI_OPENAI_BASE=http://$(hostname -s):${RBAI_PORT}/v1"
say "    cd <project-dir> && module load rocbudai"
echo

exec vllm serve "${RBAI_MODEL}" \
    --served-model-name "${RBAI_SERVED_NAME}" \
    --tensor-parallel-size "${RBAI_TP}" \
    "${RBAI_EP_ARG[@]}" \
    --max-model-len "${RBAI_MAXLEN}" \
    --max-num-seqs "${RBAI_MAXSEQS}" \
    --gpu-memory-utilization "${RBAI_GPU_UTIL}" \
    "${RBAI_VARIANT_ARGS[@]}" \
    --reasoning-parser "${RBAI_REASONING_PARSER}" --tool-call-parser "${RBAI_TOOL_PARSER}" --enable-auto-tool-choice \
    --host "${RBAI_HOST}" \
    --port "${RBAI_PORT}" \
    "${RBAI_SPEC_ARG[@]}" \
    "${RBAI_EFFORT_ARG[@]}" \
    ${RBAI_EXTRA}
