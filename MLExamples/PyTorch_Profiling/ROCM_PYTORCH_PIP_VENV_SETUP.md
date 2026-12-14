# Configuring ROCm and PyTorch

We can run the examples with either a self-contained pip environment or
site-provided ROCm and PyTorch modules. In both cases, `setup_rocm.sh` prepares
the selected environment so the job scripts remain unchanged.

> `install_rocm_pytorch.sh` performs every step below and pre-stages the test
> jobs. Follow the steps by hand only to adapt the build or debug a failure; see
> [`README_ROCM_NIGHTLY_TESTING.md`](./README_ROCM_NIGHTLY_TESTING.md) for the
> scripted path.

The commands use the settings from `local.env`. We create one first and let
`env.sh` load it:

```bash
cp local.env.example local.env
$EDITOR local.env
source env.sh
```

Set `ROCM_ENV=pip` to use the environment built below. Set `ROCM_ENV=module`
and provide both module names when the site already supplies compatible
installations:

```bash
ROCM_ENV=module
ROCM_MODULE=rocm/10.2.0
PYTORCH_MODULE=pytorch/2.11.0
```

## Creating a pip environment

`VENV_BASE` holds the `venvs` folder. It must be visible from **both** the login
node that builds the venv and the compute nodes that run the jobs, so use the
fastest *shared* filesystem available (a parallel filesystem where there is one).
Node-local paths such as `/tmp` or `/dev/shm` cannot work here, however fast they
are: the compute node would not see what the login node wrote.

```bash
mkdir -p "${VENV_BASE}/venvs"
python3 -m venv "${VENV}"
source "${VENV}/bin/activate"
```

### Select a release channel

Current released and nightly builds use parallel aggregate indexes:

```bash
# Released ROCm
ROCM_INDEX_URL=https://stable.repo.amd.com/rocm/whl-next/
ROCM_VERSION=10.2.0

# Nightly ROCm
ROCM_INDEX_URL=https://nightly.repo.amd.com/rocm/whl-next/
ROCM_VERSION=10.4.0a20261214
```

The legacy nightly index at
`https://rocm.nightlies.amd.com/whl-multi-arch/` contains builds through ROCm
7.15. It does not receive current nightlies.

### Install ROCm

```bash
pip install --pre --index-url "${ROCM_INDEX_URL}" \
    "rocm[profiler,devel,libraries,device-${GPU_ARCH}]==${ROCM_VERSION}"
```

The `rocm[...]` extras pull in the pieces this workflow needs:
- `profiler`: the ROCm profilers: `rocprof-compute`, `rocprofv3`, and
  `rocprof-sys` (bundled `_rocm_profiler`)
- `devel`: development package with headers and device code
- `libraries`: math libraries such as hipBLAS and rocBLAS
- `device-${GPU_ARCH}`: GPU-architecture kernels (`gfx942` for MI300A, `gfx90a` for
  MI250X); see the index for the architectures a given nightly ships

To validate another build, we change `ROCM_VERSION` and `ROCM_INDEX_URL` in
`local.env`, then rebuild.

### Extract development headers and device code

```bash
"${VENV}/bin/rocm-sdk" init
```

`rocm-sdk init` unpacks the `devel` payload (headers, LLVM device bitcode) into
`_rocm_sdk_devel/` inside the venv: the device bitcode HIP needs to run kernels,
and the paths `setup_rocm.sh` points at later. Initialize the tree before testing
the packaged command wrappers:

```bash
rocpd --version
```

This check requires no GPU and does not require a separate `otf2` installation.

### Install PyTorch and `transformers`

```bash
pip install --pre --index-url "${ROCM_INDEX_URL}" \
    "torch[device-${GPU_ARCH}]" \
    "torchvision[device-${GPU_ARCH}]"
pip install transformers
```

PyTorch wheels require the exact ROCm version against which they were built.
ROCm Core and PyTorch nightlies are separate builds, so a ROCm wheel can exist
for a date that has no corresponding PyTorch wheel. Select a `ROCM_VERSION`
available from both products. Otherwise pip cannot satisfy the already-installed
ROCm pin and will eventually report `ResolutionImpossible`.

The training script builds its models with `transformers`, so this package is
also required.

---

## Activating either environment

The Slurm scripts source `setup_rocm.sh`. For `ROCM_ENV=pip`, it activates the
generated module or venv and points ROCm at the extracted SDK. For
`ROCM_ENV=module`, it loads `ROCM_MODULE` followed by `PYTORCH_MODULE`.

MIOpen uses writable SQLite databases. Shared filesystems and read-only module
installations can fail with `miopenStatusInternalError`, so `setup_rocm.sh`
copies the databases to node-local storage for either environment.

```bash
source setup_rocm.sh
```

## Verify on a GPU node

```bash
source setup_rocm.sh
srun -n1 --gpus=1 python3 -c "import torch; print('torch', torch.__version__); \
x = torch.ones(4, device='cuda:0'); print('device ok:', (x+1).sum().item())"
```

Expected output resembles:

```
setup_rocm.sh: activated pip environment /.../rocm-pytorch-pip
torch 2.x+rocm10.x
device ok: 8.0
```

If you see `device ok:`, the GPU is working and your environment is ready to use.
From now on, just run `source setup_rocm.sh` in any new shell to activate it.
