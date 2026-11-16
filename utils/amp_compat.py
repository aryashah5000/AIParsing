try:
    from apex import amp
except ImportError:
    class _Amp:
        @staticmethod
        def float_function(function):
            return function

    amp = _Amp()
