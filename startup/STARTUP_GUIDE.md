# Startup Guide

This guide explains how to get the LTH environment up and running using Docker.

## Prerequisites

1. **Host machine**: Ensure that [Docker Desktop](https://docs.docker.com/desktop/) is installed and running.

## Quick Start

From the project root, run:
```bash
python startup/startup_docker.py
```

Run the following:
```bash
export PYTHONPATH=$PYTHONPATH:/workspace/prune_voc/lib
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/opt/conda/lib/python3.8/site-packages/torch/lib
```

You then must compile the CUDA extensions within the container to map them to your volume:
```bash
cd prune_voc/lib
rm -rf build/
TORCH_CUDA_ARCH_LIST="8.0" pip install -e .
```

## Running Experiments

In order to replicate the results, you must set your environment variables in every new terminal session. First set the paths:

```bash
export PYTHONPATH=$PYTHONPATH:/workspace/prune_voc/lib
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/opt/conda/lib/python3.8/site-packages/torch/lib
```

Then run the experiment:
```bash
cd /workspace/prune_voc
python trainval_net.py --dataset pascal_voc --net res18 --cuda --mGPUs --epochs 12 --bs 12 --nw 4 --kp 0.2 --lr 1e-2 --lr_decay_step 10 --rs 0 --ml 1111111
```


## Troubleshooting

1. ```ImportError: cannot import name '_C'```
    * **Cause**: Python can't find the compiled C++ extensions.
    * **Fix**: Run the ```pip install -e .``` command inside ```prune_voc/lib``` and ensure ```PYTHONPATH``` is exported.
2. ```nvcc fatal : Unsupported gpu architecture 'compute_86'```
    * **Cause**: CUDA 11.0 doesn't natively support RTX 30/40-series architectures.
    * **Fix**: Force the architecture by using ```TORCH_CUDA_ARCH_LIST="8.0"``` during the build.
3. ```ImportError: libc10.so: cannot open shared object file```
    * **Cause**: The system cannot find PyTorch's internal libraries.
    * **Fix**: Run ```export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/opt/conda/lib/python3.8/site-packages/torch/lib```.


