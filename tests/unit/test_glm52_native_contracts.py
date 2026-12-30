"""Contract checks for the GLM-5.2 shape-specialized native operator variants."""

import unittest


class Glm52NativeContractTests(unittest.TestCase):
    def test_argmax_with_value_uses_row_scaled_cores_for_draft_logits(self):
        try:
            from sgl_npu_mega.operators.native.argmax_v2 import ArgMaxWithValue
        except Exception as exc:  # pragma: no cover - depends on bladert
            raise unittest.SkipTest(f"requires bladert: {exc}") from exc

        limits = [(spec, variant.core_num) for spec, variant in ArgMaxWithValue.variants]
        self.assertIn(({'rows': 8, 'width': 19360}, 2), limits)
        row_scaled = [
            variant for spec, variant in ArgMaxWithValue.variants
            if spec.get('width') == 19360 and spec.get('rows') == range(1, 129)
        ]
        self.assertEqual(len(row_scaled), 1)
        self.assertEqual(row_scaled[0].core_num, 'rows')

    def test_glm52_indexer_wk_splits_cube_tiles(self):
        try:
            from sgl_npu_mega.operators.native.matmul_v3 import (
                MatMulV3,
                _COLMAJOR,
                _INDEXER_WK,
            )
        except Exception as exc:  # pragma: no cover - depends on bladert
            raise unittest.SkipTest(f"requires bladert: {exc}") from exc

        self.assertIs(MatMulV3[0], _COLMAJOR)
        self.assertEqual(_COLMAJOR.contract['coarse_keys'], {'cube': '*'})
        self.assertIsNone(_COLMAJOR.core_num)
        variant_map = {
            (limits.get('row'), limits.get('inner'), limits.get('column')): variant
            for limits, variant in _COLMAJOR.variants
        }
        indexer_wk = variant_map[(range(1, 129), 6144, 128)]
        self.assertIs(indexer_wk, _INDEXER_WK)
        self.assertEqual(indexer_wk.core_num, 24)
        # weights_proj keeps its existing single-core contract.
        self.assertEqual(variant_map[(range(1, 129), 6144, 32)].core_num, 1)
        # Shapes outside the specialized window keep the generic coarse
        # independent-cube contract as their fallback.
        self.assertNotIn((range(1, 129), 6144, 64), variant_map)
        self.assertEqual(variant_map[(range(1, 129), 6144, 256)].core_num, 32)

    def test_glm52_nd_mxfp8_projection_variants_select_tiled_plan(self):
        try:
            from sgl_npu_mega.operators.native.quant_batch_matmul_v3 import (
                QuantBatchMatmulV3,
                _COLUMN_MATMUL,
                _ND_MATMUL,
            )
        except Exception as exc:  # pragma: no cover - depends on bladert
            raise unittest.SkipTest(f"requires bladert: {exc}") from exc

        self.assertIs(QuantBatchMatmulV3[0], _ND_MATMUL)
        variant_map = {}
        for limits, variant in _ND_MATMUL.variants:
            key = (limits.get('row'), limits.get('inner'), limits.get('column'))
            variant_map[key] = variant
        expected = (
            (range(1, 97), 6144, 2048),
            (range(1, 129), 2048, 4096),
            (range(1, 129), 6144, 3072),
            (range(1, 129), 1536, 6144),
        )
        for key in expected:
            self.assertIs(variant_map[key], _COLUMN_MATMUL)

    def test_mla_prolog_v3_declares_cross_core_sync(self):
        try:
            from sgl_npu_mega.operators.native.mla_prolog_v3 import MlaPrologV3
        except Exception as exc:  # pragma: no cover - depends on bladert
            raise unittest.SkipTest(f"requires bladert: {exc}") from exc

        self.assertEqual(set(MlaPrologV3), {False, True})
        for query_norm, operator in MlaPrologV3.items():
            with self.subTest(query_norm=query_norm):
                self.assertIs(operator.contract['allow_sync_all'], True)
                self.assertEqual(operator.contract['coarse_keys'], {'mix': '*'})


if __name__ == '__main__':
    unittest.main()
