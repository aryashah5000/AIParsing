#pragma once

#if defined(__HIPCC__)
#include_next <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif
