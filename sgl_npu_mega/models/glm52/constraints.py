"""Serving constraints GLM-5.2/5.3 declares for itself.

Pure data on purpose: this module is imported at argument-resolution time, so
it must not pull torch, bladert or any model implementation module.
"""

from sgl_npu_mega.integration.policy import ModelConstraints

MAX_SERVING_BATCH_SIZE = 16
MAX_VERIFY_TOKENS = 128

GLM52 = ModelConstraints(
    page_size=128,
    kv_cache_dtype="fp8_e4m3",
    tp_size=8,
    tp_sizes=(8,),
    min_spec_steps=2,
    max_spec_steps=7,
    max_batch_size=MAX_SERVING_BATCH_SIZE,
    max_verify_tokens=MAX_VERIFY_TOKENS,
)
