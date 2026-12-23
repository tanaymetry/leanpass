from typing import Callable, Any, Dict

# The central registry holding all ops (both built-in and plugins)
_REGISTRY: Dict[str, Callable] = {}

def register_op(name: str, fn: Callable):
    """Register an operation, raising ValueError if its name is already in use."""
    if name in _REGISTRY:
        # A plugin collision must not replace an operation that callers rely on.
        raise ValueError(f"Op '{name}' is already registered")
    _REGISTRY[name] = fn

def op(name: str):
    """Decorator for registering ops."""
    def decorator(fn):
        register_op(name, fn)
        return fn
    return decorator

def get_op(name: str) -> Callable:
    """Retrieve an op by name."""
    if name not in _REGISTRY:
        raise KeyError(f"Op '{name}' not found. Did you install its plugin?")
    return _REGISTRY[name]

