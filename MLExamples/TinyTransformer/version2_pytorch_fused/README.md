
# Version 2: PyTorch Fused - Kernel Fusion and ROCm Tools Integration

README.md from `HPCTrainingExamples/MLExamples/TinyTransformer/version2_pytorch_fused` in the Training Examples repository

## Overview

Version 2 demonstrates the power of kernel fusion and introduces comprehensive ROCm profiling tools. Building on the baseline analysis from Version 1, this version implements targeted optimizations to achieve significant performance improvements through strategic kernel fusion, Flash Attention, and advanced ROCm profiling integration.

## Learning Objectives

After completing this version, you will be able to:

- Implement QKV fusion to reduce kernel launch overhead
- Integrate Flash Attention for memory-efficient attention computation
- Apply SwiGLU fusion in feed-forward networks
- Use ROCm profiling tools (rocprofv3, rocprof-sys, rocprof-compute) for hardware-level analysis
- Analyze kernel fusion impact on performance and memory usage
- Interpret ROCm profiling data for optimization insights
- Train on real text data and evaluate a language model by validation perplexity, not just loss
- Tune GPU training throughput and run production-scale training as an unattended SLURM batch job

## Key Optimizations Implemented

### 1. QKV Fusion

- **Problem**: Separate Q, K, V linear projections create 3 kernel launches
- **Solution**: Fused QKV projection with single kernel launch
- **Expected Benefit**: 20-30% reduction in attention overhead

### 2. Flash Attention Integration

- **Problem**: Standard attention has O(n^2) memory complexity
- **Solution**: PyTorch's scaled_dot_product_attention with Flash Attention
- **Expected Benefit**: Significant memory reduction, enables larger sequences

### 3. SwiGLU Fusion

- **Problem**: Separate gate and up projections in feed-forward network
- **Solution**: Combined gate/up computation with element-wise operations
- **Expected Benefit**: 15-25% feed-forward network speedup

### 4. Torch Compile Integration

- **Problem**: Remaining kernel launch overhead
- **Solution**: Automatic fusion through torch.compile()
- **Expected Benefit**: Additional 10-20% speedup through automatic optimizations

## Workshop Exercises

> [!TIP]
> You can also run this exercise in a container via Apptainer.
> Follow the [general Apptainer instructions](../../README_apptainer.md) and run the `cd HPCTrainingExamples/MLExamples/TinyTransformer/version2_pytorch_fused` and `pip3 install -r requirements.txt` steps inside the container.
>
> If you want to use `rocprof-sys` (Step 2) and `rocprof-compute` (Step 3) you can install them inside the container with:
> ```bash
> source ./setup_profilers_apptainer.sh
> ```
> The installation only happens the first time; source the script again in every new shell to set `ROCM_PATH` and `LD_LIBRARY_PATH`.
> `rocprof-compute analyze` additionally needs particular Python packages, which the script installs into a separate venv `./venv-analyze`. Put it first on `PATH` only when analyzing:
> ```bash
> PATH=$PWD/venv-analyze/bin:$PATH rocprof-compute analyze -p workloads/ver2/MI300A_A1 --list-stats
> ```

**Host–GPU affinity:** On multi-NUMA systems, it is crucial to pin the CPU cores, local memory, and GPU correctly. Poor affinity increases cross-socket traffic significantly causing misleading timings.
A quick way to pin the Python process to the first CPU and GPU is:
```bash
ROCR_VISIBLE_DEVICES=0 numactl -C 0 -m 0
```
See the [Affinity exercises](https://github.com/amd/HPCTrainingExamples/tree/main/Affinity) for how to discover your topology and set the affinity accordingly.


### Exercise 1: Kernel Fusion Analysis

**Objective**: Compare the unfused, fused, and compiled configurations on the same `tiny_llama_v2.py` code path to quantify the benefits of fusion.


#### Step 1: Three-way throughput comparison

From `version2_pytorch_fused/`, run the same batch size, sequence length, and step count three times. Save each run to its own `--profile-dir` so JSON summaries do not overwrite each other.

```bash
cd version2_pytorch_fused

# 1. Unfused baseline (equivalent to Version 1)
python tiny_llama_v2.py \
  --batch-size 8 --seq-len 128 --num-steps 30 --disable-all-fusion \
  --profile-dir ./bench_no_fusion

# 2. Fused QKV + Flash Attention + SwiGLU
python tiny_llama_v2.py \
  --batch-size 8 --seq-len 128 --num-steps 30 \
  --profile-dir ./bench_fused

# 3. Fused + torch.compile
python tiny_llama_v2.py \
  --batch-size 8 --seq-len 128 --num-steps 30 --enable-torch-compile \
  --profile-dir ./bench_torch_compile
```

Compare the performance you see for the different models. What are the differences?

#### Step 2: Optional operator-level profiling

Compare the kernel launch patterns between the three cases with the built-in PyTorch profiler:

```bash
python tiny_llama_v2.py \
  --batch-size 8 --seq-len 128 --num-steps 10 --enable-pytorch-profiler \
  --profile-dir ./fusion_analysis
```
Open the Chrome trace or TensorBoard timeline and compare the unfused and fused versions. Do you see the ~43% fewer attention-related kernels per layer reported by the Python script?

#### Reference results

The following reference results have been obtained on an MI300A with PyTorch 2.9.1 and ROCm 7.2.0 with the same model setup as described above.

| Configuration | Throughput (samples/s) | Avg batch time (ms) | Peak device memory (MB) |
|-----------------|------------------------|---------------------|-------------------------|
| `--disable-all-fusion` (V1-equivalent) | 293 | 27.3 | 998 |
| Default fused | 437 | 18.3 | 967 |
| `--enable-torch-compile` | 794 | 10.1 | 875 |

On this setup, fusion yields ~**1.5×** throughput over the unfused path; adding `torch.compile` reaches ~**2.7×** vs. unfused and ~**1.8×** vs. fused alone.
With the short sequence length of `seq=128`, the majority of the memory is consumed by the weights and gradients leading to only minor differences in peak memory between the versions.
Continue to exercise 2 to learn more about the impact of kernel fusion and Flash Attention on the memory consumption.

### Exercise 2: Flash Attention Memory Analysis

**Objective**: Show how peak device memory scales with sequence length for naive attention vs. Flash Attention.

#### Memory scaling of unfused and fused attention

Next, investigate how the memory consumption scales if we increase the sequence length with both naive unfused attention and the fused Flash Attention kernel.
For this, enable `--enable-memory-profiling` so the summary reports **peak device memory** per run. Keep `batch-size 4` and `num-steps 20` fixed while sweeping sequence length.
Run this for both variants and compare the scaling. Below, you can find some reference results to compare to.

```bash
for seq_len in 128 256 512 1024; do
    python tiny_llama_v2.py \
        --seq-len $seq_len \
        --batch-size 4 \
        --num-steps 20 \
        --enable-memory-profiling \
        --profile-dir ./flash_attention_seq${seq_len}
done
```

#### Reference results

The following reference results have been obtained on an MI300A with PyTorch 2.9.1 and ROCm 7.2.0 with the same model setup as described above.

| Configuration | seq=128 | seq=256 | seq=512 | seq=1024 |
|---------------|---------|---------|---------|----------|
| `--disable-all-fusion` | 764 | 1031 | 1669 | 3471 |
| Default fused (Flash Attention) | 764 | 967 | 1414 | 2302 |
| Ratio | 1.00x | 1.06x | 1.18x | 1.51x |

Clearly, the fused attention kernel reduces the required memory significantly. Why is that?
Unfused attention materializes an $S \times S$ attention matrix, so the peak memory rises close to **quadratically** in sequence length once that tensor dominates. Flash Attention avoids storing the full matrix as it computes the local attention scores on-the-fly resulting in a roughly **linear** scaling in $S$. At `seq=128`, exhibit the same memory footprint since the the majority of the occupied memory is consumed by the weights and activations. The attention matrix only becomes the dominant factor for larger sequence lengths.

Does the further fusion with `torch.compile` lower the peak even more? Try it out!

### Exercise 3: Using ROCm Tools

**Objective**: Explore ROCm profiling tools for hardware-level optimization.

AMD offers three performance profiling tools for ROCm based applications:
 - `rocprofv3` (hotspot analysis and timeline traces)
 - `rocprof-sys` (hotspot and timeline profiling including CPU and MPI)
 - `rocprof-compute` (in-depth profiling of kernel)

For more details about each tool, see
[Appendix C of the TECHNICAL_APPENDICES.md](https://github.com/amd/HPCTrainingExamples/blob/main/MLExamples/TinyTransformer/TECHNICAL_APPENDICES.md#appendix-c-rocm-profiling-tools-reference).

#### Step 1: rocprofv3 Basic Profiling

Running rocprofv3 to collect GPU hotspots on this example would look like this:

```bash
rocprofv3 --kernel-trace -S --stats --truncate-kernels --output-format csv -- \
     python tiny_llama_v2.py --batch-size 8 --seq-len 128 --num-steps 30
```

View the `<hostname>/<pid>_kernel_stats.csv` file to see the GPU kernel hotspots.

Note: Since the statistics are computed per kernel name, the `--truncate-kernels` argument might collapse kernels with similar signatures into the same truncated name.

#### Step 2: rocprof-sys System Analysis

To collect a comprehensive timeline trace with host and device activity, run rocprof-sys as shown below:

```bash
rocprof-sys-run --profile --trace -- python tiny_llama_v2.py --batch-size 8 --seq-len 128 --num-steps 30
```

Copy the `<name>.pftrace` file to your laptop to visualize with the Perfetto browser based tool at [https://ui.perfetto.dev](https://ui.perfetto.dev).

A full-run trace collects all data for every part of the application including data loading, the forward/backward pass, and the optimizer step together.
This can lead to a massive amount of profiling data and make it hard to isolate a specific part of the model we are interested in.
The `--selected-regions` option is useful to limit the data collection to specific regions of interest in the codebase.
`tiny_llama_v2.py` already wraps each major phase of the training step in a `torch.cuda.nvtx.range(...)` call, so you can toggle collection to just the part you care about:

| ROCTx region name | Covers |
|---|---|
| `data_loading` | Fetching and moving the batch to the device |
| `forward_pass_fused` | The full forward pass (including the nested `attention` region below) |
| `attention` | Just the attention computation inside the forward pass |
| `backward_pass_fused` | The backward pass (`loss.backward()`) |
| `optimizer_step` | The optimizer step and gradient zeroing |

Pass one of these names to `--selected-regions` to restrict collection to that region:

```bash
rocprof-sys-run --rocm=kernel,roctx --selected-regions=attention -T -o rsys_attention -- \
    python tiny_llama_v2.py --batch-size 8 --seq-len 128 --num-steps 10
```

`--rocm=kernel,roctx` enables the collection of kernel-dispatches and ROCTx markers, and `--selected-regions=attention` tells rocprof-sys to only record activity between the `attention` range's start and stop markers.
The resulting trace shows just the attention kernels, with the data loading, rest-of-forward, backward, and optimizer steps filtered out. Region names must match a ROCTx range name used in the code exactly, and you can pass a comma-separated list to select multiple named regions at once (e.g. `--selected-regions=attention,optimizer_step`). See AMD's [Performance Profiling on AMD GPUs - Part 7: AI/PyTorch Edition](https://rocm.blogs.amd.com/software-tools-optimization/profiling-guide/ai_tinyopenfold/README.html) blog for more on this workflow.

#### Step 3: rocprof-compute Advanced Analysis

To collect roofline data, run the following command:

```bash
rocprof-compute profile -n roof --roof-only --device 0 -- python tiny_llama_v2.py --batch-size 8 --seq-len 128 --num-steps 5
```

This only collects the roofline counter data (`workloads/roof/<GPU_ARCH>/roofline.csv`). Generate the plot from the collected profiling data with

```bash
rocprof-compute analyze -p workloads/roof/<GPU_ARCH>
```

This writes a single interactive HTML file, `empirRoof_gpu-0.html`, into the workload directory; open it in a browser.

To collect a profile, then analyze a particular kernel dispatch, run the following commands:

```bash
rocprof-compute profile -n ver2 --no-roof -k Cijk -- python3 tiny_llama_v2.py --batch-size 8 --seq-len 128 --num-steps 5
rocprof-compute analyze -p workloads/ver2/MI300A_A1 --list-stats >& stats.txt
rocprof-compute analyze -p workloads/ver2/MI300A_A1 --dispatch 928 >& dispatch_928.txt
```

The `-k Cijk` filter limits the profile to the GEMM kernels (their names start with `Cijk`), since these take the largest share of the GPU time in the rocprofv3 hotspot list from Step 1.
The `--list-stats` option provides a hotspot list of GPU kernels and a list of dispatches. Pick a dispatch of the
kernel that you want to analyze further and use that in the subsequent analyze command as `928`.

### Exercise 4: Training on Real Text

**Objective**: After focusing on profiling and optimizing the key kernels of the LLM architecture, the next step is to apply these to actual training on a real dataset.
For this, we'll use the [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) dataset to train the model to auto-complete sentences.

#### Step 1: Environment setup

Besides the `pytorch` package already used in the previous exercises, this exercise requires the `tokenizers` and `datasets` packages. On AAC6, the former is already provided by the `pytorch` module, so it's sufficient to run:
```bash
pip install --user datasets
```
On other systems, you might need to install both. If you're running inside an Apptainer container as described in the [general Apptainer instructions](../../README_apptainer.md), both are already installed via `requirements.txt` in your `venv-pt`.

The text is tokenized with the pretrained GPT-2 tokenizer (`--wiki-tokenizer`, default `gpt2`, vocab size 50,257) fetched from HuggingFace. The tokenized corpus is cached in `wiki_cache/` the first time the training script is executed with the new dataset enabled:
```bash
python3 tiny_llama_v2.py --dataset wikipedia --wiki-num-docs 3000
```
The flag `--dataset wikipedia` enables streaming the first `--wiki-num-docs` articles from [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) (the dataset is not downloaded in full).
After the first execution, the cached corpus is used directly.

#### Step 2: Track learning quality

Add `--eval-interval` to switch `tiny_llama_v2.py` from throughput profiling to quality tracking. Instead of samples/sec, it now reports **training/validation loss and validation perplexity** (lower is better) and periodic sample completions.
With `--save-checkpoints`, it also saves the best model so far:

```bash
python3 tiny_llama_v2.py --dataset wikipedia --wiki-num-docs 3000 \
    --hidden-dim 256 --num-layers 4 --seq-len 128 --batch-size 16 \
    --num-steps 1000 --eval-interval 50 --save-checkpoints --output-dir ./quality_runs
```

The metrics of the run are written to `quality_runs/<timestamp>/metrics.json`.
Run the training and follow the resulting metrics. How do training and validation loss evolve, and how large is the gap between them? What does the final perplexity suggest about how much more the model could learn?

#### Step 3: Try completions yourself

Once you trained a first model, you can use the `evaluate_model.py` script to test its usefulness. Simply run:
```bash
python3 evaluate_model.py --checkpoint <path/to/best_model.pt> \
    --wiki-num-docs 3000 --interactive --temperature 0.8
```
which will provide you with a prompt. Enter a sentence stub and press `Enter` and let the model auto-complete the sentence for you.

Important: `--wiki-num-docs`/`--wiki-tokenizer` must match what the checkpoint was trained with, so the same cached corpus/tokenizer loads. The `--temperature` flag controls how greedily the next token will be sampled. Temperature can help avoid repetition loops on lightly-trained models by allowing less likely tokens to be chosen and thus slightly increasing the stochasticity.


### Exercise 5: Throughput Tuning and Production-Scale Training

Next, we'll investigate how our previous optimizations impact the actual training throughput on the new dataset.

#### Step 1: Measure the effect of `torch.compile` and batch size

First, try the previous optimizations and investigate if the previous improvements still show for the more realistic dataset. You can compare your results to the reference numbers provided below.
```bash
python3 tiny_llama_v2.py --dataset wikipedia --hidden-dim 768 --num-layers 12 --num-heads 12 --seq-len 128 --batch-size 32 --num-steps 100
python3 tiny_llama_v2.py --dataset wikipedia --hidden-dim 768 --num-layers 12 --num-heads 12 --seq-len 128 --batch-size 32 --num-steps 100 --enable-torch-compile
python3 tiny_llama_v2.py --dataset wikipedia --hidden-dim 768 --num-layers 12 --num-heads 12 --seq-len 128 --batch-size 128 --num-steps 100 --enable-torch-compile
```

Reference results (142M params, vocab 50,257 from the pretrained `gpt2` tokenizer, seq 128, full `SPX` MI300A):

| Config | s/step | tokens/sec |
|---|---|---|
| Fusion only, batch 32 | 0.114 | 36,100 |
| + `torch.compile` (mode=default), batch 32 | 0.098 | 41,700 |
| + `torch.compile`, batch 128 | 0.343 | 47,800 |

The absolute numbers can vary across software versions and systems, but the relative improvements should be comparable.


#### Step 2: Run the production job

Next, we will run a more production-sized training job using a batch job.
You can refer to the `train_job.sbatch` for AAC6, but be aware that you will need to adapt the SLURM settings for other systems, e.g. partition names, time limits, hardware available, software modules.
The script launches a training run on the full 100,000-article dataset (~124M tokens, up to 100,000 steps, `--dropout 0.1`) with our prior optimizations enabled (kernel fusion, `torch.compile`).
You can submit it (directly on AAC6 or with modification on other systems) with
```bash
sbatch train_job.sbatch

# Override any setting without editing the file:
sbatch --export=ALL,NUM_STEPS=20000,WIKI_NUM_DOCS=20000 train_job.sbatch
```

You can monitor the run by monitoring the run's `metrics.json` (or the SLURM log in `slurm_logs/`).
Compared to the short run in Exercise 4, this run trains a larger model on far more data for many more steps. The validation loss should fall steadily and then plateau.

A run with this configuration should reach a stable validation perplexity around **37** after roughly 30,000 steps and produces fluent, if simple and repetitive, Wikipedia-style completions.


## Architecture Enhancements and Fusion Techniques

Kernel fusion combines multiple operations into a single GPU kernel to reduce memory bandwidth
requirements and kernel launch overhead. For the underlying math (bandwidth-reduction formulas,
Flash Attention memory complexity, SwiGLU derivation), see
[TINY_LLAMA_ARCHITECTURE.md](../TINY_LLAMA_ARCHITECTURE.md) and
[Appendix B of TECHNICAL_APPENDICES.md](../TECHNICAL_APPENDICES.md#appendix-b-mathematical-reference).
For the general fusion/memory-layout/Flash-Attention coding patterns these optimizations follow,
see [Appendix D](../TECHNICAL_APPENDICES.md#appendix-d-optimization-patterns-catalog). The
sections below show only how `tiny_llama_v2.py` itself implements each optimization.

### 1. QKV Fusion

When `--enable-qkv-fusion` is active, `FusedAttention` projects Q, K, and V in a single GEMM
instead of three, then splits the result with a cheap tensor-view operation (no memory copy):

```python
if self.fusion_config.enable_qkv_fusion and self.qkv_proj is not None:
    qkv = self.qkv_proj(x)  # one GEMM instead of three
    q = qkv[:, :, :q_size].view(batch_size, seq_len, self.n_heads, self.head_dim)
    k = qkv[:, :, q_size:q_size + kv_size].view(batch_size, seq_len, self.n_kv_heads, self.head_dim)
    v = qkv[:, :, q_size + kv_size:].view(batch_size, seq_len, self.n_kv_heads, self.head_dim)
```

### 2. Flash Attention

When `--enable-flash-attention` is active (the default), attention uses PyTorch's
`scaled_dot_product_attention`, which never materializes the full $S \times S$ attention matrix:

```python
attn_output = F.scaled_dot_product_attention(
    q, k, v,
    attn_mask=None,
    dropout_p=self.fusion_config.flash_attention_dropout if self.training else 0.0,
    is_causal=True,
)
```

Exercise 2 above measures how this changes peak memory scaling with sequence length in practice.

### 3. SwiGLU Fusion (`FusedSwiGLU`, `tiny_llama_v2.py`)

When `--enable-swiglu-fusion` is active, the gate and up projections are combined into one GEMM:

```python
if self.fusion_config.enable_swiglu_fusion and self.gate_up_proj is not None:
    gate_up = self.gate_up_proj(x)
    gate, up = gate_up.chunk(2, dim=-1)
    intermediate = F.silu(gate) * up
```

### 4. `torch.compile` Integration

`--enable-torch-compile` wraps the model with `torch.compile()`, letting PyTorch automatically
fuse remaining elementwise/reduction operations and specialize kernels for the model's shapes.
See Exercise 1's three-way comparison for the measured effect on this workload.

### Expected Performance Gains

| Optimization | Impact | Memory Reduction | Kernel Reduction |
|-------------|--------|------------------|------------------|
| **QKV Fusion** | 1.2-1.4x | 15-25% | 33% (3→1 kernels) |
| **Flash Attention** | 1.3-2.0x | 50-80% | 20% fewer kernels |
| **SwiGLU Fusion** | 1.1-1.3x | 10-20% | 50% (2→1 kernels) |
| **Torch Compile** | 1.1-1.2x | 5-10% | 10-30% |

These are general expectations from the optimization literature; see Exercise 1's reference
results table above for the actual measured numbers on this workload.

## Troubleshooting

### Flash Attention Compatibility

```bash
# Check PyTorch version compatibility
python -c "import torch; print(torch.__version__); print(hasattr(torch.nn.functional, 'scaled_dot_product_attention'))"
```

For general ROCm profiling and memory troubleshooting (permissions, OOM, numerical instability),
see [Appendix F of TECHNICAL_APPENDICES.md](../TECHNICAL_APPENDICES.md#appendix-f-debugging-and-troubleshooting-guide).

## Expected Learning Outcomes

### Technical Skills Developed

- **Kernel Fusion Techniques**: Practical implementation of operation fusion
- **Memory Optimization**: Understanding memory-efficient algorithm design
- **ROCm Profiling Mastery**: Comprehensive hardware profiling skills
- **Performance Analysis**: Data-driven optimization decision making

### Performance Engineering Insights

- **Amdahl's Law in Practice**: Understanding optimization impact distribution
- **Memory vs. Compute Trade-offs**: Balancing different optimization strategies
- **Hardware Utilization**: Maximizing GPU resource utilization
- **Scaling Characteristics**: How optimizations affect different workload sizes

## Next Steps

After mastering Version 2:

1. **Analyze fusion impact** across different model and batch configurations
2. **Identify remaining bottlenecks** using ROCm profiling data
3. **Prepare optimization targets** for Version 3 (Triton kernels)
4. **Document lessons learned** for production deployment
5. **Establish performance baselines** for advanced optimizations

**Ready for Custom Kernels? Proceed to [Version 3: Triton Integration](../version3_triton/README.md)**

