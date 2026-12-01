"""Install the SGLang-side hooks provided by this package."""

from sgl_npu_mega.integration.draft_step import install_draft_step
from sgl_npu_mega.integration.profile_follow import install_profile_follow


def register() -> None:
    install_profile_follow()
    install_draft_step()
