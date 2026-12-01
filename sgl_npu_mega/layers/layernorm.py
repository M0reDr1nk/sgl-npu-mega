import torch
import torch.nn as nn

class RMSNorm(nn.Module):
    def __init__(self,
                 hidden_size: int,
                 eps: float = 1e-6,
                 var_hidden_size: int | None = None,
                 dtype: torch.dtype | None = None,
                 with_bias: bool = False
                 )->None:
        super().__init__()
        self.hidden_size = hidden_size
        self.variance_epsilon = eps
        self._last_add_rms_norm_rstd: torch.Tensor | None = None
        weight_dtype = dtype or torch.get_default_dtype()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=weight_dtype))
        self.with_bias = with_bias
        if with_bias:
            self.bias = torch.nn.Parameter(torch.zeros(hidden_size), requires_grad=False)

    def forward(
            self,
            x: torch.Tensor,
            residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            if x.device.type != "npu":
                return torch.nn.functional.rms_norm(x, self.weight.shape, self.weight, self.variance_epsilon), x
            import torch_npu

            y, _ = torch_npu.npu_rms_norm(x, self.weight, epsilon=self.variance_epsilon)
            return y, x

        import torch_npu
        y, rstd, residual = torch_npu.npu_add_rms_norm(x, residual, self.weight, epsilon=self.variance_epsilon)
        # Keep the captured tensor for semantic accuracy dumps.
        self._last_add_rms_norm_rstd = rstd
        if self.with_bias:
            y = torch.add(y, self.bias)
        return y, residual
