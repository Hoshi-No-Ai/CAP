# Installation

Run the commands below in Bash, from the root of the CAP checkout unless a
different directory is specified. Use a dedicated Conda environment for CAP.

Obtain the code:

```bash
git clone --branch main https://github.com/Hoshi-No-Ai/CAP.git
cd CAP
```

## 1. System requirements

| Component | Version / requirement |
| --- | --- |
| OS | Linux x86-64; Ubuntu 20.04 or 22.04 |
| Python | 3.8 |
| PyTorch / torchvision | 1.13.1 / 0.14.1, CUDA 11.7 wheels |
| Simulator | NVIDIA Isaac Gym Preview 4 |
| CUDA compiler | CUDA Toolkit 11.7, including `nvcc` |
| C++ compiler | A GCC/G++ version supported by CUDA 11.7, such as GCC 9 or 11 |
| GPU | NVIDIA GPU and a driver compatible with CUDA 11.7 |

NVIDIA's [Isaac Gym download page](https://developer.nvidia.com/isaac-gym/download)
lists Ubuntu 18.04/20.04 and Python 3.6-3.8. CAP uses Python 3.8; its development
setup also runs on Ubuntu 22.04. Isaac Lab and Isaac Sim are separate simulators
and cannot replace Isaac Gym in this code.

Install the system build and graphics libraries:

```bash
sudo apt-get update
sudo apt-get install -y build-essential libeigen3-dev libgl1 libglib2.0-0 libgomp1 libvulkan1
```

Install the driver and [CUDA Toolkit 11.7](https://docs.nvidia.com/cuda/archive/11.7.1/cuda-installation-guide-linux/index.html)
if they are not already available. Select the toolkit used to compile the
raytracing extension:

```bash
export CUDA_HOME=/usr/local/cuda-11.7
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version
nvidia-smi
```

Adjust `CUDA_HOME` if the toolkit is installed elsewhere. The CUDA version shown
by `nvidia-smi` describes driver capability; `nvcc --version` identifies the
selected compiler. PyTorch's CUDA wheel includes runtime libraries, but does
not supply `nvcc`. Selecting a CUDA 12.x compiler with PyTorch's CUDA 11.7 build
will fail the extension's CUDA version check.

## 2. Create the Conda environment

Install [Miniconda](https://docs.conda.io/projects/conda/en/latest/user-guide/install/linux.html)
or use an existing Conda installation, then create and activate the environment:

```bash
conda create -n cap python=3.8.20 pip=24.2 -y
conda activate cap
python -m pip install pip==24.2 setuptools==75.1.0 wheel==0.44.0
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
```

If `conda activate` is not configured yet, run `conda init bash` and open a new
terminal before running this step.

Activate `cap` and select the same CUDA toolkit in each new terminal. The library
path above lets Isaac Gym find Conda's `libpython3.8.so` and the CUDA libraries.

## 3. Install PyTorch and Python dependencies

Install the CUDA 11.7 wheels from the [official PyTorch index](https://pytorch.org/get-started/previous-versions/#v1131):

```bash
python -m pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 \
    --extra-index-url https://download.pytorch.org/whl/cu117
python -m pip install -r requirements.txt
```

Alternatively, install the same PyTorch/CUDA versions through Conda before
installing `requirements.txt`:

```bash
conda install pytorch==1.13.1 torchvision==0.14.1 pytorch-cuda=11.7 -c pytorch -c nvidia -y
python -m pip install -r requirements.txt
```

`requirements.txt` includes the Python dependencies for training, playback and
ONNX export. The PyTorch version constraints accept the installed `+cu117`
wheels or the equivalent Conda packages. Isaac Gym, the four local CAP packages,
the driver, CUDA compiler and system libraries require the separate steps in
this guide.

The default ONNX Runtime package uses the CPU for graph optimization and
validation. This does not change PyTorch training or simulation on the GPU.

## 4. Install Isaac Gym Preview 4

Download and extract Preview 4 from the
[NVIDIA archive](https://developer.nvidia.com/isaac-gym/download), then install
its Python package. Replace the path below with the extracted SDK location:

```bash
python -m pip install --no-build-isolation -e /path/to/isaacgym/python
```

Keep the extracted SDK in place because this is an editable installation.
Install the pinned dependencies in step 3 before Isaac Gym so its broad
dependency constraints do not select a newer PyTorch or NumPy version.

## 5. Install the CAP packages

From the CAP repository root:

```bash
python -m pip install --no-build-isolation -e ./raytracing
python -m pip install --no-build-isolation -e ./dreamer
python -m pip install --no-build-isolation -e ./rsl_rl
python -m pip install --no-build-isolation -e ./legged_gym
python -m pip check
```

Use these four packages from this checkout; CAP extends their interfaces.
The raytracing build imports PyTorch, uses Eigen and compiles CUDA code with
`nvcc`. Disabling build isolation makes the installed PyTorch available during
that build. Both `ninja` and the system C++ compiler are required.

## 6. Verify the installation

Check the simulator, PyTorch CUDA runtime and raytracing extension in one process.
Isaac Gym must be imported before PyTorch:

```bash
python - <<'PY'
import isaacgym
from isaacgym import gymapi
import torch
import torchvision
import _raytracing
import raytracing
import dreamer
import rsl_rl
import legged_gym

print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda)
print('torchvision:', torchvision.__version__)
assert torch.version.cuda == '11.7'
assert torch.cuda.is_available(), 'PyTorch cannot access an NVIDIA GPU'
print('GPU:', torch.cuda.get_device_name(0))
print('Raytracing extension:', _raytracing.__file__)
for package in [raytracing, dreamer, rsl_rl, legged_gym]:
    print(package.__name__, package.__file__)
PY
python legged_gym/legged_gym/scripts/train.py --help
```

The four package paths should point to this checkout. A short simulator smoke
run can then check environment creation and the training entry point:

```bash
python legged_gym/legged_gym/scripts/train.py --task=g1_cap --headless \
    --num_envs=64 --max_iterations=2 --run_name=installation_check
```

This checks startup only. Use the full training configuration in
[training.md](training.md) for policy learning.

## Optional: ONNX Runtime on the GPU

CPU ONNX optimization and validation work with the default installation. If
you need CUDA-specific ONNX optimization, replace the CPU runtime with the
CUDA 11.x build:

```bash
python -m pip uninstall -y onnxruntime
python -m pip install onnxruntime-gpu==1.18.0
```

Install the CUDA/cuDNN libraries required by the
[ONNX Runtime compatibility table](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#cuda-11x)
and expose their library directories through `LD_LIBRARY_PATH`. The 1.18.x
CUDA 11.x packages are built for CUDA 11.8 and cuDNN 8.x. Keep `CUDA_HOME`
pointing to the compiler selected for PyTorch and raytracing.

Set `OPTIMIZE_USE_GPU = True` in `scripts/export.py` only after verifying that
an ONNX inference session actually uses `CUDAExecutionProvider`; listing the
provider alone does not prove its shared libraries can be loaded. Install only
one of `onnxruntime` and `onnxruntime-gpu` in an environment.

## Common installation issues

- **`libpython3.8.so.1.0` is missing:** activate `cap` and set
  `LD_LIBRARY_PATH` as shown in step 2.
- **CUDA compiler and PyTorch versions differ:** check `CUDA_HOME`,
  `nvcc --version` and `torch.version.cuda`; rebuild raytracing with CUDA 11.7.
- **`torch` is missing during the raytracing build:** install step 3 first and
  use `--no-build-isolation` for the editable install.
- **An unsupported GNU compiler is selected:** set `CC` and `CXX` to a
  CUDA-11.7-compatible GCC/G++ pair before building, for example
  `export CC=gcc-11` and `export CXX=g++-11` when that pair is installed.
- **Isaac Gym reports that PyTorch was imported first:** start a new Python
  process and import `isaacgym` before `torch`.
