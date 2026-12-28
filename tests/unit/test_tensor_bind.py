"""Unit tests for integration.tensor_bind."""

import dataclasses
import importlib.util
import unittest
from types import SimpleNamespace


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class TensorBindTests(unittest.TestCase):
    def test_bind_inplace_copies_dynamic_and_checks_persistent(self):
        import torch
        from sgl_npu_mega.integration.tensor_bind import FieldBinder

        pool = torch.zeros(2, 4)
        bound = SimpleNamespace(
            kv_seq_len=torch.zeros(1, dtype=torch.int32),
            k_cache=[pool],
            mask=torch.zeros(4, dtype=torch.bool),
        )
        binder = FieldBinder.bind_inplace(
            bound,
            ignored_fields=("mask",),
            persistent_fields=("k_cache",),
        )
        binder.sync(
            SimpleNamespace(
                kv_seq_len=torch.tensor([5], dtype=torch.int32),
                k_cache=[pool],
                mask=torch.ones(8, dtype=torch.bool),
            )
        )
        self.assertEqual(bound.kv_seq_len.tolist(), [5])
        with self.assertRaises(RuntimeError):
            binder.sync(
                SimpleNamespace(
                    kv_seq_len=bound.kv_seq_len,
                    k_cache=[torch.zeros(2, 4)],
                )
            )

    def test_stage_object_supports_copy_and_bind_direct(self):
        import torch
        from sgl_npu_mega.integration.tensor_bind import AddressChangedError, FieldBinder

        @dataclasses.dataclass
        class Batch:
            seq: torch.Tensor
            pool: list

        pool = [torch.zeros(2)]
        src = Batch(seq=torch.tensor([1, 2]), pool=pool)
        staged, binder = FieldBinder.stage_object(src, bind_direct=False)
        self.assertNotEqual(staged.seq.data_ptr(), src.seq.data_ptr())
        binder.sync(Batch(seq=torch.tensor([3, 4]), pool=pool))
        self.assertEqual(staged.seq.tolist(), [3, 4])

        staged_direct, direct_binder = FieldBinder.stage_object(src, bind_direct=True)
        self.assertEqual(staged_direct.seq.data_ptr(), src.seq.data_ptr())
        direct_binder.sync(src)
        with self.assertRaises(AddressChangedError):
            direct_binder.sync(Batch(seq=torch.tensor([5, 6]), pool=pool))

    def test_copy_into_rejects_aliased_shape_or_dtype_mismatch(self):
        import torch
        from sgl_npu_mega.integration.tensor_bind import copy_into

        base = torch.arange(4, dtype=torch.int32)
        with self.assertRaises(RuntimeError):
            copy_into(base, base[:2], "seq")
        with self.assertRaises(RuntimeError):
            copy_into(base, base.view(torch.float32), "seq")

    def test_stage_object_tracks_zero_dim_persistent_tensor(self):
        import torch
        from sgl_npu_mega.integration.tensor_bind import FieldBinder

        @dataclasses.dataclass
        class ScalarBatch:
            step: torch.Tensor

        src = ScalarBatch(step=torch.tensor(0, dtype=torch.int32))
        staged, binder = FieldBinder.stage_object(src, bind_direct=True)
        self.assertEqual(staged.step.data_ptr(), src.step.data_ptr())
        binder.sync(src)
        with self.assertRaises(RuntimeError):
            binder.sync(ScalarBatch(step=torch.tensor(1, dtype=torch.int32)))


if __name__ == "__main__":
    unittest.main()
