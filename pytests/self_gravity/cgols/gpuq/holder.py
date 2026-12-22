"""Idle CUDA placeholder for gpuq.sh: one tiny array keeps a compute context on the GPU.

Once the context exists it touches $GPUQ_READY_FILE (if set), so gpuq.sh can check that the holder is the only
compute process on the card.
"""

import os
import time

import jax.numpy as jnp

x = jnp.zeros(16)
x.block_until_ready()
if os.environ.get("GPUQ_READY_FILE"):
    open(os.environ["GPUQ_READY_FILE"], "w").close()
while True:
    time.sleep(3600)
