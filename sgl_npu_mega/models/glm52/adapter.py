"""Serving ABI 2; capture and replay stay inside the GLM runtimes."""

from sgl_npu_mega.models.glm52.glm5_2 import Glm52MTPMegaKernel, Glm52MegaKernel
from sgl_npu_mega.models.glm52.glm5_2_mtp import Glm52MTPProposer


Target = Glm52MegaKernel


class SuffixProposer(Glm52MTPProposer):
    """MTP proposer variant used by the fused NextN suffix graph."""

    positions_are_metadata = True
    include_seed_in_output = True
    identity_recurrent_sampling = True
    skip_position_zero_mask = True


class NextN(Glm52MTPMegaKernel):
    """NextN provider that records and replays the fused MTP suffix graph."""

    sglang_postprocessed_layout = True
    suffix_proposer = SuffixProposer

    def capture_suffix_graph(self, **inputs):
        """Record the fused MTP suffix graph for the given serving inputs."""
        return self._mtp_graph_runner.record_suffix(
            bind_serving_inputs=getattr(
                inputs["first_batch_info"], "_packed_suffix_storage", False
            ),
            tune_serving_capture=True,
            **inputs,
        )

    def build_open_draft_capture(self):
        """Build a draft capture that the surrounding ``run_once`` walk can replay."""
        return self._mtp_graph_runner.build_open_draft_capture()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        mtp = self.model.mtp_model
        if not mtp.index_share_for_mtp_iteration or mtp.num_mtp_layers != 1:
            raise RuntimeError("NextN requires the MK single-layer IndexShare policy")
        if mtp.layers[0].mtp_block.self_attn.indexer is None:
            raise RuntimeError("Suffix step zero requires a local indexer")
