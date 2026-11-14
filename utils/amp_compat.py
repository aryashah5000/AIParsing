"""Small compatibility layer for the legacy Apex decorators.

The project only used Apex for float32 annotations on custom autograd
functions; optimization was performed with ordinary PyTorch backward calls.
Modern PyTorch/ROCm does not need Apex for these operations.
"""


class _AmpCompat:
    @staticmethod
    def float_function(function):
        return function


amp = _AmpCompat()
