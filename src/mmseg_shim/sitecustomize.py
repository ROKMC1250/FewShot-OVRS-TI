"""Stub out the compiled mmcv operators that mmseg pulls in at import time.

There is no prebuilt mmcv wheel for torch 2.10 / cu128, and the SegEarth-OV3 inference
path never calls those operators, so replacing load_ext is enough to let mmcv-lite stand
in. Put this directory at the front of PYTHONPATH and Python imports it on startup.

If a path ever does call one, the MagicMock will silently return nonsense: build mmcv.
"""
try:
    from unittest.mock import MagicMock
    import mmcv.utils.ext_loader as _el

    def _stub_load_ext(name, funcs):
        return MagicMock()

    _el.load_ext = _stub_load_ext
except Exception:
    # mmcv absent: nothing to shim
    pass
