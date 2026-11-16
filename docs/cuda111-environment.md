# Isolated RTX 3080 / CUDA 11.1 environment

This workspace has a separate Python environment and compiled source copy:

| Component | Location / version |
| --- | --- |
| Python environment | `.runtime/envs/aiparsing-cu111` (Python 3.7.12) |
| PyTorch / torchvision | `1.8.1+cu111` / `0.9.1+cu111` |
| CUDA compiler | `.runtime/toolchains/cuda11.1`, nvcc 11.1.105 |
| C++ compiler | `.runtime/toolchains/vs2019`, MSVC 14.27.29110 |
| Windows SDK | 10.0.19041.0 |
| Isolated source and binaries | `.runtime/source-cu111` |
| Build architecture / language | `sm_86` / C++14 |
| Build logs and check results | `.runtime/logs` |

The old `segformerhuman` environment and the main working copy's native binaries
remain available. CUDA files were extracted from the signed NVIDIA installer,
without installing its old display driver. Visual Studio Build Tools 2019 was
installed alongside the existing Visual Studio installation, with the SDK and
v14.27 compiler component. Both installer signatures were verified.

## Use it from PowerShell

Run these commands from the project root:

```powershell
.\tools\run_cuda111.ps1 -c "import torch; print(torch.__version__, torch.version.cuda)"
.\tools\run_cuda111.ps1 tools/check_cuda111.py --config-file configs/InclusiveHuman10k/InclusiveHuman10k_AIParsing_R101_early_stopping.yaml --report C:/Projects/AIParsing/.runtime/logs/compatibility-check.json --with-data
.\tools\run_cuda111.ps1 -m unittest discover -s tests -p 'test_*.py'
```

The wrapper temporarily selects the environment, CUDA paths and source copy,
then restores the calling shell's environment and working directory. It uses
the existing Miniconda installation in the user's profile. Relative Python
paths resolve inside `.runtime/source-cu111`. Use absolute paths for reports
or other output you want in the main workspace. The isolated `checkpoints`
directory is a junction to the main workspace's checkpoint directory.

The separate source copy matters: the main working copy contains `.pyd` files
compiled against PyTorch 1.7. Simply activating the new Python environment
while running from the main source directory could load those incompatible
binaries. The wrapper selects the newly rebuilt copies instead.

After editing project sources or configuration, refresh the isolated copy:

```powershell
.\tools\sync_cuda111_source.ps1
```

This copies sources and preserves the isolated `.pyd` files. It does not mirror
deletions; renamed/deleted modules may need manual cleanup in the isolated copy.
If you change native C++/CUDA/Cython sources, rebuild before running:

```powershell
cmd /d /c .runtime\build-cu111.cmd
```

The local build command is configured for this machine's absolute paths. It
activates the environment, calls `vcvarsall.bat x64 10.0.19041.0 -vcvars_ver=14.27`,
sets `CUDA_HOME`, `CUDA_PATH`, `TORCH_CUDA_ARCH_LIST=8.6`, `MAX_JOBS=2`,
`DISTUTILS_USE_SDK=1`, and `MSSdk=1`, and builds the two CUDA extensions plus
the Cython extensions. C++14 is applied only to the isolated setup scripts.

## Reproducing the package installation

`AIParsing_env_windows_cu111.yaml` describes the intended Python dependencies.
For this machine, the existing environment was cloned into the local prefix,
then only the PyTorch/torchvision wheels were replaced with official CUDA 11.1
builds. The unused Conda CUDA 10.1 runtime package was removed. Pillow 8.2.0 was
reinstalled from its Windows wheel because the cloned Conda build could not load
its TIFF dependency. An exact package inventory is saved in `.runtime/logs`.

Official sources:

- [PyTorch previous versions](https://docs.pytorch.org/get-started/previous-versions/)
- [NVIDIA CUDA 11.1 Windows requirements](https://docs.nvidia.com/cuda/archive/11.1.0/cuda-installation-guide-microsoft-windows/index.html)
- [Microsoft VS2019 compiler component IDs](https://github.com/MicrosoftDocs/visualstudio-docs/blob/main/docs/install/includes/vs-2019/workload-component-id-vs-build-tools.md)

## Scope of the checks

The compatibility check verifies architecture support, GPU matrix multiplication,
NMS through both native modules, ROIAlign forward/backward, Cython imports,
and construction of the configured model on the GPU. The automated CPU tests
exercise validation and early-stopping behavior.

On this machine, all operator checks and all eight automated tests passed.
The optional real-data check also passed: a single validation image was loaded
and processed by the untrained model without an architecture warning. The JSON
report records timings and the exact binary paths so the original and rebuilt
extensions can be distinguished. This is an execution check, not a quality score.

These checks do not establish that real training losses and gradients remain
finite. The earlier NaN issue and representative training/validation timing
are separate follow-up checks before starting a full run.
