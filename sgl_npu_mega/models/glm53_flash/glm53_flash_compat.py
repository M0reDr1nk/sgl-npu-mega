"""Capture-time switches for independent GLM-5.3-Flash performance comparisons."""

from sgl_npu_mega.integration.env import env_flag


def draft_local_top1_enabled():
    return env_flag("SGLANG_GLM53_FLASH_MK_DRAFT_LOCAL_TOP1", default=True, strict=True)


def direct_route_enabled():
    return env_flag("SGLANG_GLM53_FLASH_MK_DIRECT_ROUTE", strict=True)


def dsa_masked_scatter_enabled():
    return env_flag("SGLANG_GLM53_FLASH_MK_DSA_MASKED_SCATTER", strict=True)


def kda_direct_state_enabled():
    return env_flag("SGLANG_GLM53_FLASH_MK_KDA_DIRECT_STATE", strict=True)


def share_draft_pages_enabled():
    return env_flag("SGLANG_GLM53_FLASH_MK_SHARE_DRAFT_PAGES", strict=True)
