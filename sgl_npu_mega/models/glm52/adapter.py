"""Serving ABI 2; capture and replay stay inside the GLM runtimes."""

import os

from sgl_npu_mega.models.glm52.glm5_2 import Glm52MTPMegaKernel, Glm52MegaKernel
from sgl_npu_mega.models.glm52.glm5_2_mtp import Glm52MTPProposer


Target = Glm52MegaKernel


class SuffixProposer(Glm52MTPProposer):
    positions_are_metadata = True
    include_seed_in_output = True
    identity_recurrent_sampling = True
    skip_position_zero_mask = True


class NextN(Glm52MTPMegaKernel):
    sglang_postprocessed_layout = True
    suffix_proposer = SuffixProposer

    def capture_suffix_graph(self, **inputs):
        bind_direct = (
            os.getenv("MK_NIGHT_DRAFT_DIRECT") == "1"
            and getattr(inputs["first_batch_info"], "_packed_suffix_storage", False)
        )
        return self._mtp_graph_runner.forward(
            capture_only=True, warm_run=False,
            bind_serving_inputs=bind_direct,
            tune_serving_capture=os.getenv("MK_NIGHT_DRAFT_TUNE") == "1",
            **inputs,
        )

    def build_open_draft_capture(self):
        return self._mtp_graph_runner.build_open_draft_capture()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        mtp = self.model.mtp_model
        if not mtp.index_share_for_mtp_iteration or mtp.num_mtp_layers != 1:
            raise RuntimeError("NextN requires the MK single-layer IndexShare policy")
        if mtp.layers[0].mtp_block.self_attn.indexer is None:
            raise RuntimeError("Suffix step zero requires a local indexer")
