"""Stub for the GPU (container) run: ygoai.rl.jax/__init__.py imports distrax at module level for RL helpers that this
project never calls (rlt_model computes its own losses). distrax pulls tensorflow-probability 0.25, which does not import
under JAX 0.11. Any attribute access raises, so an accidental use cannot pass silently."""


def __getattr__(name):
    raise AttributeError(f"distrax.{name} is not available in the GPU run (stub; see code/stubs/distrax.py)")
