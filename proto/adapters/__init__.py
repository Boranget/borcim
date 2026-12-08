"""Adapters: the outside world implemented behind the domain ports.

Import concrete modules (``adapters.rime``, ``adapters.suggestions`` ...) rather
than this package, so an optional dependency such as ONNX is only loaded by the
adapter that needs it.
"""
