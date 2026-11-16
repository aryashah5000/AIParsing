# AIParsing Resources

## Knowledge
- [Local implementation](maskrcnn_benchmark/modeling/detector/generalized_rcnn.py): authoritative source for this checkout's model wiring; follow imports over inherited comments.
- [Training loop](maskrcnn_benchmark/engine/trainer.py): actual loss aggregation and parameter update sequence.
- [PyTorch Quickstart](https://docs.pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html): modules, tensors, data loaders, and inference concepts. Modern documentation; this repo declares PyTorch 1.7.1.
- [PyTorch optimization tutorial](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html): gradients and optimizer steps.
- [Repository README](README.md): original requirements, scripts, and paper attribution.
- [NVIDIA CUDA C Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/): GPU execution and CUDA concepts. Use for understanding kernels, devices, and architecture compatibility.
- [PyTorch C++/CUDA extensions](https://docs.pytorch.org/docs/stable/cpp_extension.html): the build boundary between Python and native operators. Use for extension compilation and troubleshooting.
- [COCO data format](https://cocodataset.org/#format-data): the source annotation contract used by InclusiveHuman-10k. Use when inspecting conversion assumptions.

## Wisdom (Communities)
No community preference established; focus first on code-reading practice.

## Gaps
Paper-level architecture details need separate primary-source reading before a deeper architecture lesson. The current Windows stack is useful for learning and smoke tests, but its PyTorch/CUDA/GPU versions are not a clean matched baseline.
