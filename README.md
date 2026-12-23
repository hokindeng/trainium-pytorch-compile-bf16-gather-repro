# torch.compile + bf16 autocast: argmax followed by gather fails with NRT status 1006

**Area:** torch.compile + bf16 autocast · run-time error · **Status:** reproduces on torch-neuronx 2.14.3.1 with neuronx-cc 2.29 (December 2026) · **Run time:** a few minutes

Nearest-neighbour matching, the `argmax` of a similarity matrix followed by `gather` with those indices, fails at run time when it is compiled and run under `torch.autocast("neuron", dtype=torch.bfloat16)`:

```python
sim = F.normalize(x1, dim=-1) @ F.normalize(x2, dim=-1).transpose(1, 2)  # [B, N, N]
idx = sim.argmax(dim=-1)
aligned = torch.gather(x2, dim=1, index=idx.unsqueeze(-1).expand(-1, -1, x2.shape[-1]))
```

```
B=4 N=196 D=64 bf16=1 backward=1
  cpu       loss 1.33654  max index 195
  eager     loss 1.33654  max index 195  indices equal to CPU: 100.0%
  compiled  RuntimeError: NRT Execution error occurred on Neuron for operation=model_default error message="NRT EXECUTION FAILED: Async execution failed with NRT status: 1006, one or more indirect memcopies and/or embedding updates are out of bound"
```

It fails for N = 16, 64, 128, 196 and 250, with or without a backward pass and for feature widths 16, 64 and 256. N = 300 runs and returns the right indices. Without autocast (fp32) the compiled function is correct at N = 196, and eager mode with bf16 autocast is correct at every N tried. The indices on CPU and in eager mode are all in range (max index N - 1).

In the library this stops VICRegL, which matches the patch tokens of two views this way, from running compiled in bf16.

## Expected

The compiled function runs under bf16 autocast and returns the same indices as eager mode, as it does in fp32 and at N = 300.

## Why it matters

Nearest-neighbour matching (`argmax` then `gather`) is used by dense self-supervised methods and by retrieval-style losses. The function compiles, then fails at run time with an out-of-bound message although every index is in range.

## Run

Needs a Trainium instance with the Neuron PyTorch packages (we used the DLAMI environment `aws_neuronx_venv_torch_neuronx_2_14_3_1`); uses one NeuronCore. No dataset and no library other than `torch` and `torch-neuronx`.

```bash
python run.py
python run.py 196 0 1
python run.py 196 1 0
python run.py 16 1 1
python run.py 250 1 1
python run.py 300 1 1
```

Every run ends with a `RESULT:` line. To pick a core: `NEURON_RT_VISIBLE_CORES=3 python run.py`.

Files: `run.py` (the matching step on CPU, eager and compiled, with or without bf16 and a backward pass).

## Output on trn2

```
$ python run.py
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
B=4 N=196 D=64 bf16=1 backward=1
  cpu       loss 1.33654  max index 195
  eager     loss 1.33654  max index 195  indices equal to CPU: 100.0%
  compiled  RuntimeError: NRT Execution error occurred on Neuron for operation=model_default error message="NRT EXECUTION FAILED: Async execution failed with NRT status: 1006, one or more indirect memcopies and/or embedding updates are out of bound" Note: 
RESULT: BUG REPRODUCED (compiled run fails)

$ python run.py 196 0 1
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
B=4 N=196 D=64 bf16=0 backward=1
  cpu       loss 1.33575  max index 195
  eager     loss 1.33575  max index 195  indices equal to CPU: 100.0%
  compiled  loss 1.33575  max index 195  indices equal to CPU: 100.0%
RESULT: runs

$ python run.py 196 1 0
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
B=4 N=196 D=64 bf16=1 backward=0
  cpu       loss 1.33654  max index 195
  eager     loss 1.33654  max index 195  indices equal to CPU: 100.0%
  compiled  RuntimeError: NRT Execution error occurred on Neuron for operation=model_default error message="NRT EXECUTION FAILED: Async execution failed with NRT status: 1006, one or more indirect memcopies and/or embedding updates are out of bound" Note: 
RESULT: BUG REPRODUCED (compiled run fails)

$ python run.py 16 1 1
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
B=4 N=16 D=64 bf16=1 backward=1
  cpu       loss 1.56508  max index 15
  eager     loss 1.56508  max index 15  indices equal to CPU: 100.0%
  compiled  RuntimeError: NRT Execution error occurred on Neuron for operation=model_default error message="NRT EXECUTION FAILED: Async execution failed with NRT status: 1006, one or more indirect memcopies and/or embedding updates are out of bound" Note: 
RESULT: BUG REPRODUCED (compiled run fails)

$ python run.py 250 1 1
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
B=4 N=250 D=64 bf16=1 backward=1
  cpu       loss 1.31589  max index 249
  eager     loss 1.31589  max index 249  indices equal to CPU: 100.0%
  compiled  RuntimeError: NRT Execution error occurred on Neuron for operation=model_default error message="NRT EXECUTION FAILED: Async execution failed with NRT status: 1006, one or more indirect memcopies and/or embedding updates are out of bound" Note: 
RESULT: BUG REPRODUCED (compiled run fails)

$ python run.py 300 1 1
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
B=4 N=300 D=64 bf16=1 backward=1
  cpu       loss 1.30713  max index 299
  eager     loss 1.30713  max index 299  indices equal to CPU: 100.0%
  compiled  loss 1.30713  max index 299  indices equal to CPU: 100.0%
RESULT: runs
```

Same text as a file: [`results/trn2_output.txt`](results/trn2_output.txt).

## Environment

```
torch-neuronx             : 2.14.3.1.5+b3b0a82
torch                     : 2.14.0+cpu
neuronx-cc                : 2.29.40821.0+49bd17bc
nki                       : 0.8.1+48175565016.gc1567cff
Neuron driver             : 2.32.27.0
aws-neuronx-runtime-lib   : 2.36.47.0-16ab5d80c
aws-neuronx-collectives   : 2.36.15.0-8875d385c
aws-neuronx-tools         : 2.34.58.0-e55ceef94
instance type             : trn2.48xlarge
logical NeuronCore config : 2
device usable from torch  : yes
OS                        : Linux-7.0.0-1021-aws-x86_64-with-glibc2.39
Python                    : 3.12.3
```

(`python -m torch_neuronx.collect_env`, Neuron DLAMI venv `aws_neuronx_venv_torch_neuronx_2_14_3_1`.)

## Context

Found while adding Trainium support (native PyTorch backend) to [stable-pretraining](https://github.com/galilai-group/stable-pretraining), a self-supervised learning library, by comparing every method with CPU on identical weights, inputs and random draws. Reported to the AWS Neuron team as [aws-neuron/torch-neuronx#1076](https://github.com/aws-neuron/torch-neuronx/issues/1076).

Author: Hokin Deng · License: Apache-2.0
