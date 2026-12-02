# Overview

The scripts facilitate training FNO models and comprehensive evaluation of trained models with visualization and analysis capabilities.

# Training
Main training script for 1D/2D/3D Fourier Neural Operator models.

**Features:**
- Supports distributed and input sharded training with PyTorch
- Configurable via YAML configuration files
- Tensorboard logging integration
- Checkpoint saving and resuming
- Multiple optimizer and learning rate scheduler options
- Benchmarking
- Mixed precision and torch.compile
- Power and energy measurement

**Usage:**
```bash
python train.py --config config.yaml 
```


# NEOPIC Evaluation
Comprehensive evaluation script for trained FNO models with visualization for PIC in 1D/2D/3D

**Usage:**
 ```bash
 python eval.py --config  config.yaml
 ```


# Benchmark

## Profile

The script allows you to profile training using either Nsight Systems or Torch profile. Additionally, Torch profiler can be used to profile only inference.

To launch Nsight systems do: 

`nsys profile -o profile_report  python fno_profile.py --config=config.yaml`

For distributed training do:

```bash
nsys profile -o nsys_report \
    -t cuda,nvtx,osrt \
    python -m torch.distributed.launch --nproc_per_node=4 fno_profile.py \
        --config=config.yaml
```

Thesea are additional `nsys` args that can be used:
```bash
PROFILER_ARGS_NSYS=(
-t cuda,nvtx,cudnn,cublas,mpi,ucx,osrt
-s cpu 
--gpu-metrics-device=all
--stats=true 
--capture-range=cudaProfilerApi
--capture-range-end=stop 
--cudabacktrace all 
-x true 
--cuda-memory-usage true 
--nic-metrics true
--export hdf,json
-o $PROFILE_PATH
)
```

To launch Torch profiler do:

`python fno_profile.py --config=config.yaml`

## FLOP/MAC Caculation

The script can calculate FLOP/MAC used by the code using [torchprofile](https://github.com/zhijian-liu/torchprofile) or [calcflops](https://github.com/MrYxJ/calculate-flops.pytorch).

To get FLOPS for custom operations set:
`ENABLE_FLOP_WRAPPERS=1 python calc_flops.py --config=config.yaml`

## Torch Compile

The script benchmarks various compile mode strategies: ['eager', 'default', 'reduce-overhead', 'max-autotune','max-autotune-no-cudagraphs'] using `torch.compile` for training and inference.

To run inference benchmark with all the compile mode strategies do:

`python fno_compile.py --config=config.yaml --compile_eval=2 --input_shape 5 3 10000`

To run training benchmark with compile mode do:

`python fno_compile.py --config=config.yaml --compile_train=1 --compile_mode=mode`

where `mode` can be any of the strategies mentioned above.

Additionally `--use_amp=1` and `--use_complex_amp=1` can be used to train with mixed precision.