"""Shared layers for the MLX SD parts (UNet, text encoders, VAE): weights kept as a dict of MLX arrays under their
diffusers / Hugging Face names, NHWC activations, optional 8-bit linears, and LoRAs added on the fly
(y += scale * up(down(x))) so the 8-bit weights never need rewriting and LoRAs can change between pictures."""
import mlx.core as mx


def silu(x):
    return x * mx.sigmoid(x)


def gelu(x):
    import math
    return 0.5 * x * (1 + mx.erf(x / math.sqrt(2.0)))


def wrap_pad(x, p):
    """(N, H, W, C) padded by p on every side with the opposite edge (circular), as PyTorch's circular padding."""
    x = mx.concatenate([x[:, -p:], x, x[:, :p]], axis=1)
    return mx.concatenate([x[:, :, -p:], x, x[:, :, :p]], axis=2)


class Weights:
    def __init__(self, weights, dtype=mx.float16, bits=None, group_size=64, quant_min_rows=256):
        """weights: {name: mx.array in torch layout}; 4-D convs become OHWI. A (int8, scale) pair from an SDNQ 8-bit
        copy arrives as name -> ("sdnq", q, scale). bits=8: big linears stay compressed on the GPU."""
        self.dtype = dtype
        self.w, self.q = {}, {}
        self.bits, self.group_size = bits, group_size
        self.lora = {}  # module name -> [(down, up, scale)]
        for k in list(weights):
            v = weights.pop(k)
            if isinstance(v, tuple):  # SDNQ: int8 * scale, per row ([out, in]) or per group ([out, groups, size])
                q = v[1]
                v = (q.astype(mx.float32) * v[2].astype(mx.float32)).astype(dtype)
                if q.ndim == 3:
                    v = v.reshape(q.shape[0], -1)
            if v.ndim == 4:
                v = v.transpose(0, 2, 3, 1)
            if v.dtype != dtype and v.dtype in (mx.float32, mx.bfloat16, mx.float16):
                v = v.astype(dtype)
            if bits and v.ndim == 2 and k.endswith(".weight") and v.shape[1] % group_size == 0 \
                    and v.shape[0] >= quant_min_rows and "embed" not in k:
                q = mx.quantize(v, group_size=group_size, bits=bits)
                mx.eval(q)
                self.q[k[: -len(".weight")]] = q
                self.w[k] = mx.zeros((v.shape[0], 0), dtype=dtype)  # placeholder: keeps the shape lookups working
                continue
            self.w[k] = v

    def _lin(self, x, name, bias=True):
        q = self.q.get(name)
        if q is not None:
            y = mx.quantized_matmul(x, *q, transpose=True, group_size=self.group_size, bits=self.bits)
        else:
            y = x @ self.w[name + ".weight"].T
        for down, up, s in self.lora.get(name, ()):
            y = y + ((x @ down.T) @ up.T) * s
        b = self.w.get(name + ".bias") if bias else None
        return y + b if b is not None else y

    circular = False  # 🧱 Seamless: every convolution wraps around the edges (PyTorch's padding_mode="circular")

    def _conv(self, x, name, stride=1, padding=None):
        wt = self.w[name + ".weight"]
        pad = wt.shape[1] // 2 if padding is None else padding

        def conv(inp, k, p, st):
            if self.circular and p:
                return mx.conv2d(wrap_pad(inp, p), k, stride=st, padding=0)
            return mx.conv2d(inp, k, stride=st, padding=p)
        y = conv(x, wt, pad, stride)
        for down, up, s in self.lora.get(name, ()):
            y = y + mx.conv2d(conv(x, down, down.shape[1] // 2 if padding is None else padding, stride), up) * s
        b = self.w.get(name + ".bias")
        return y + b if b is not None else y

    def _gn(self, x, name, groups=32, eps=1e-5):
        b, h, w, c = x.shape
        xf = x.astype(mx.float32).reshape(b, h * w, groups, c // groups)
        mean = xf.mean(axis=(1, 3), keepdims=True)
        var = xf.var(axis=(1, 3), keepdims=True)
        xf = ((xf - mean) * mx.rsqrt(var + eps)).reshape(b, h, w, c).astype(x.dtype)
        return xf * self.w[name + ".weight"] + self.w[name + ".bias"]

    def _ln(self, x, name, eps=1e-5):
        return mx.fast.layer_norm(x, self.w[name + ".weight"], self.w[name + ".bias"], eps)

    def set_loras(self, loras):
        """loras: {module name: [(down, up, scale)]} in torch layout; convs converted to OHWI here."""
        self.lora = {}
        for name, items in loras.items():
            if name + ".weight" not in self.w:
                continue
            out = []
            for down, up, s in items:
                if down.ndim == 4:
                    down, up = down.transpose(0, 2, 3, 1), up.transpose(0, 2, 3, 1)
                out.append((down.astype(self.dtype), up.astype(self.dtype), float(s)))
            self.lora[name] = out
