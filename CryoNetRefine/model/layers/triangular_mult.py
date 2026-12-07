import torch
from torch import Tensor, nn

from CryoNetRefine.model.layers import initialize as init


def _chunked_input_projections(module, x: Tensor, mask: Tensor, chunk_size: int):
    """Build gated triangle inputs without materializing 2*D full tensors."""
    dim = x.shape[-1]
    a = torch.empty((*x.shape[:-1], dim), dtype=torch.float32, device=x.device)
    b = torch.empty_like(a)
    mask = mask.unsqueeze(-1)

    for start in range(0, x.shape[1], chunk_size):
        end = min(x.shape[1], start + chunk_size)
        x_chunk = module.norm_in(x[:, start:end])
        mask_chunk = mask[:, start:end]

        p = module.p_in(x_chunk)[..., :dim]
        g = module.g_in(x_chunk)[..., :dim]
        g.sigmoid_()
        p.mul_(g).mul_(mask_chunk)
        a[:, start:end].copy_(p)

        p = module.p_in(x_chunk)[..., dim:]
        g = module.g_in(x_chunk)[..., dim:]
        g.sigmoid_()
        p.mul_(g).mul_(mask_chunk)
        b[:, start:end].copy_(p)

    return a, b


def _chunked_output_gate(module, triangle: Tensor, x: Tensor, chunk_size: int):
    """Apply the output projection and gate in-place by pair-row chunks."""
    for start in range(0, x.shape[1], chunk_size):
        end = min(x.shape[1], start + chunk_size)
        triangle_chunk = triangle[:, start:end]
        projected = module.p_out(module.norm_out(triangle_chunk))
        x_chunk = module.norm_in(x[:, start:end])
        gate = module.g_out(x_chunk)
        gate.sigmoid_()
        projected.mul_(gate)
        triangle[:, start:end].copy_(projected)
    return triangle


def _chunked_triangle_product(
    a: Tensor,
    right: Tensor,
    chunk_size: int,
    *,
    outgoing: bool,
):
    """Evaluate the triangle contraction in bounded output-row chunks."""
    triangle = torch.empty_like(a)
    batch, channels, inner, columns = right.shape
    right_bmm = right.reshape(batch * channels, inner, columns)
    for start in range(0, a.shape[1], chunk_size):
        end = min(a.shape[1], start + chunk_size)
        if outgoing:
            left = a[:, start:end].permute(0, 3, 1, 2).contiguous()
        else:
            left = a[:, :, start:end].permute(0, 3, 2, 1).contiguous()
        rows = left.shape[2]
        left_bmm = left.reshape(batch * channels, rows, inner)
        product = torch.bmm(left_bmm, right_bmm)
        product = product.reshape(batch, channels, rows, columns).permute(0, 2, 3, 1)
        triangle[:, start:end].copy_(product)
    return triangle


@torch.compiler.disable
def kernel_triangular_mult(
    x,
    direction,
    mask,
    norm_in_weight,
    norm_in_bias,
    p_in_weight,
    g_in_weight,
    norm_out_weight,
    norm_out_bias,
    p_out_weight,
    g_out_weight,
    eps,
):
    try:
        from cuequivariance_torch.primitives.triangle import triangle_multiplicative_update
        return triangle_multiplicative_update(
            x,
            direction=direction,
            mask=mask,
            norm_in_weight=norm_in_weight,
            norm_in_bias=norm_in_bias,
            p_in_weight=p_in_weight,
            g_in_weight=g_in_weight,
            norm_out_weight=norm_out_weight,
            norm_out_bias=norm_out_bias,
            p_out_weight=p_out_weight,
            g_out_weight=g_out_weight,
            eps=eps,
        )
    except ImportError:
        # Fallback to PyTorch implementation if CUDA kernels are not available
        raise ImportError("CUDA kernels not available. Please set use_kernels=False or install compatible cuequivariance_ops.")


class TriangleMultiplicationOutgoing(nn.Module):
    """TriangleMultiplicationOutgoing."""

    def __init__(self, dim: int = 128) -> None:
        """Initialize the TriangularUpdate module.

        Parameters
        ----------
        dim: int
            The dimension of the input, default 128

        """
        super().__init__()

        self.norm_in = nn.LayerNorm(dim, eps=1e-5)
        self.p_in = nn.Linear(dim, 2 * dim, bias=False)
        self.g_in = nn.Linear(dim, 2 * dim, bias=False)

        self.norm_out = nn.LayerNorm(dim)
        self.p_out = nn.Linear(dim, dim, bias=False)
        self.g_out = nn.Linear(dim, dim, bias=False)

        init.bias_init_one_(self.norm_in.weight)
        init.bias_init_zero_(self.norm_in.bias)

        init.lecun_normal_init_(self.p_in.weight)
        init.gating_init_(self.g_in.weight)

        init.bias_init_one_(self.norm_out.weight)
        init.bias_init_zero_(self.norm_out.bias)

        init.final_init_(self.p_out.weight)
        init.gating_init_(self.g_out.weight)

    def forward(
        self,
        x: Tensor,
        mask: Tensor,
        use_kernels: bool = False,
        chunk_size: int | None = None,
    ) -> Tensor:
        """Perform a forward pass.

        Parameters
        ----------
        x: torch.Tensor
            The input data of shape (B, N, N, D)
        mask: torch.Tensor
            The input mask of shape (B, N, N)
        use_kernels: bool
            Whether to use the kernel

        Returns
        -------
        x: torch.Tensor
            The output data of shape (B, N, N, D)

        """
        if use_kernels:
            # Debug: print weight shapes
            print(f"Debug - p_in_weight shape: {self.p_in.weight.shape}")
            print(f"Debug - g_in_weight shape: {self.g_in.weight.shape}")
            print(f"Debug - p_out_weight shape: {self.p_out.weight.shape}")
            print(f"Debug - g_out_weight shape: {self.g_out.weight.shape}")
            
            return kernel_triangular_mult(
                x,
                direction="outgoing",
                mask=mask,
                norm_in_weight=self.norm_in.weight,
                norm_in_bias=self.norm_in.bias,
                p_in_weight=self.p_in.weight,
                g_in_weight=self.g_in.weight,
                norm_out_weight=self.norm_out.weight,
                norm_out_bias=self.norm_out.bias,
                p_out_weight=self.p_out.weight,
                g_out_weight=self.g_out.weight,
                eps=1e-5,
            )

        if chunk_size is not None and not self.training:
            a, b = _chunked_input_projections(self, x, mask, chunk_size)
            right = b.permute(0, 3, 2, 1).contiguous()
            del b
            triangle = _chunked_triangle_product(
                a, right, chunk_size, outgoing=True
            )
            del a, right
            return _chunked_output_gate(self, triangle, x, chunk_size)

        # Input gating: D -> D
        x = self.norm_in(x)
        x_in = x
        x = self.p_in(x) * self.g_in(x).sigmoid()

        # Apply mask
        x = x * mask.unsqueeze(-1)

        # Split input and cast to float
        a, b = torch.chunk(x.float(), 2, dim=-1)

        # Triangular projection
        x = torch.einsum("bikd,bjkd->bijd", a, b)

        # Output gating
        x = self.p_out(self.norm_out(x)) * self.g_out(x_in).sigmoid()

        return x


class TriangleMultiplicationIncoming(nn.Module):
    """TriangleMultiplicationIncoming."""

    def __init__(self, dim: int = 128) -> None:
        """Initialize the TriangularUpdate module.

        Parameters
        ----------
        dim: int
            The dimension of the input, default 128

        """
        super().__init__()

        self.norm_in = nn.LayerNorm(dim, eps=1e-5)
        self.p_in = nn.Linear(dim, 2 * dim, bias=False)
        self.g_in = nn.Linear(dim, 2 * dim, bias=False)

        self.norm_out = nn.LayerNorm(dim)
        self.p_out = nn.Linear(dim, dim, bias=False)
        self.g_out = nn.Linear(dim, dim, bias=False)

        init.bias_init_one_(self.norm_in.weight)
        init.bias_init_zero_(self.norm_in.bias)

        init.lecun_normal_init_(self.p_in.weight)
        init.gating_init_(self.g_in.weight)

        init.bias_init_one_(self.norm_out.weight)
        init.bias_init_zero_(self.norm_out.bias)

        init.final_init_(self.p_out.weight)
        init.gating_init_(self.g_out.weight)

    def forward(
        self,
        x: Tensor,
        mask: Tensor,
        use_kernels: bool = False,
        chunk_size: int | None = None,
    ) -> Tensor:
        """Perform a forward pass.

        Parameters
        ----------
        x: torch.Tensor
            The input data of shape (B, N, N, D)
        mask: torch.Tensor
            The input mask of shape (B, N, N)
        use_kernels: bool
            Whether to use the kernel

        Returns
        -------
        x: torch.Tensor
            The output data of shape (B, N, N, D)

        """
        if use_kernels:
            return kernel_triangular_mult(
                x,
                direction="incoming",
                mask=mask,
                norm_in_weight=self.norm_in.weight,
                norm_in_bias=self.norm_in.bias,
                p_in_weight=self.p_in.weight,
                g_in_weight=self.g_in.weight,
                norm_out_weight=self.norm_out.weight,
                norm_out_bias=self.norm_out.bias,
                p_out_weight=self.p_out.weight,
                g_out_weight=self.g_out.weight,
                eps=1e-5,
            )

        if chunk_size is not None and not self.training:
            a, b = _chunked_input_projections(self, x, mask, chunk_size)
            right = b.permute(0, 3, 1, 2).contiguous()
            del b
            triangle = _chunked_triangle_product(
                a, right, chunk_size, outgoing=False
            )
            del a, right
            return _chunked_output_gate(self, triangle, x, chunk_size)

        # Input gating: D -> D
        x = self.norm_in(x)
        x_in = x
        x = self.p_in(x) * self.g_in(x).sigmoid()

        # Apply mask
        x = x * mask.unsqueeze(-1)

        # Split input and cast to float
        a, b = torch.chunk(x.float(), 2, dim=-1)

        # Triangular projection
        x = torch.einsum("bkid,bkjd->bijd", a, b)

        # Output gating
        x = self.p_out(self.norm_out(x)) * self.g_out(x_in).sigmoid()

        return x
