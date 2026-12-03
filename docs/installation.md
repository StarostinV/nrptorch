# Installation

```
pip install nrptorch
```

nrptorch requires Python 3.10 or newer, PyTorch 2.1 or newer, and NumPy.

For GPU runs, install the CUDA build of PyTorch first (see the selector on
[pytorch.org](https://pytorch.org/get-started/locally/)), then install
nrptorch. Installing nrptorch first can pull in a CPU-only PyTorch build.
Check the device with:

```python
import torch
print(torch.cuda.is_available())
```

The sampler runs on the device you pass as `device=` (default `"cpu"`).

## From source

```
git clone https://github.com/StarostinV/nrptorch
cd nrptorch
pip install -e ".[dev]"      # adds pytest, scipy, arviz for the test suite
```

To build this documentation locally:

```
pip install -e ".[docs]"
mkdocs build --strict
```
