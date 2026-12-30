"""ByteGuard-SLM: Non-instruction bidirectional byte-level Transformer guard."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from byteguard_slm.byte_features import NUM_BYTE_FEATURES, build_byte_class_table
from byteguard_slm.tokenizer import DEFAULT_MAX_SEQ_LEN, VOCAB_SIZE

TAG_NAMES: tuple[str, ...] = (
    "phishing_url",
    "smishing_urgency",
    "homoglyph",
    "invisible_chars",
    "leetspeak",
    "prompt_injection",
)
NUM_TAGS = len(TAG_NAMES)

# Safe mask fill value for both FP32 and FP16 CUDA AMP (avoids -inf / -1e9 overflow).
_MASK_NEG_FILL = -1.0e4


@dataclass
class ByteGuardConfig:
    vocab_size: int = VOCAB_SIZE
    d_model: int = 192
    n_layers: int = 8
    n_heads: int = 6
    n_kv_heads: int = 2
    d_ff: int = 480
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN
    rope_theta: float = 10000.0
    use_byte_features: bool = True
    use_local_conv: bool = True
    use_dual_pooling: bool = True
    num_pool_heads: int = 4
    num_tags: int = NUM_TAGS
    dropout: float = 0.1

    def to_dict(self) -> dict[str, int | float | bool]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, int | float | bool]) -> ByteGuardConfig:
        return cls(**data)

    @classmethod
    def from_preset(cls, preset: str) -> ByteGuardConfig:
        if preset == "standard":
            return cls()
        if preset == "nano":
            return cls(
                d_model=128,
                n_layers=5,
                n_heads=4,
                n_kv_heads=2,
                d_ff=320,
                max_seq_len=DEFAULT_MAX_SEQ_LEN,
                dropout=0.1,
            )
        raise ValueError(f"Unknown preset '{preset}'. Expected 'standard' or 'nano'.")


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * inv_rms).to(x.dtype) * self.weight


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)  # [max_seq_len, head_dim // 2]
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def apply_rotary(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # q: [B, H, T, D], k: [B, KV, T, D]
        seq_len = q.shape[2]
        cos = self.cos_cached[:seq_len].to(q.dtype).unsqueeze(0).unsqueeze(0)  # [1, 1, T, D // 2]
        sin = self.sin_cached[:seq_len].to(q.dtype).unsqueeze(0).unsqueeze(0)

        def _rotate(t: torch.Tensor) -> torch.Tensor:
            t_even = t[..., 0::2]
            t_odd = t[..., 1::2]
            r_even = t_even * cos - t_odd * sin
            r_odd = t_even * sin + t_odd * cos
            return torch.stack((r_even, r_odd), dim=-1).flatten(-2)

        return _rotate(q), _rotate(k)


class ByteClassEmbedding(nn.Module):
    """Embeds deterministic UTF-8 structural priors (ASCII class, URL syntax, UTF-8 lead/cont)."""

    def __init__(self, d_model: int, hidden_dim: int = 32) -> None:
        super().__init__()
        table = torch.tensor(build_byte_class_table(), dtype=torch.float32)  # [260, 8]
        self.register_buffer("byte_table", table, persistent=True)
        self.fc1 = nn.Linear(NUM_BYTE_FEATURES, hidden_dim)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(hidden_dim, d_model)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, input_ids: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        feats = self.byte_table[input_ids].to(target_dtype)  # [B, T, 8]
        return self.fc2(self.act(self.fc1(feats)))  # [B, T, d_model]


class MultiScaleByteConv(nn.Module):
    """Parallel depthwise byte convolutions (k=3, 5, 7) to capture UTF-8 multi-byte glyphs."""

    def __init__(self, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.dw3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.dw5 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model)
        self.dw7 = nn.Conv1d(d_model, d_model, kernel_size=7, padding=3, groups=d_model)
        self.act = nn.SiLU()
        self.pw = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask_f: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C], mask_f: [B, T, 1] float/model dtype (1 for valid, 0 for pad)
        h = self.norm(x) * mask_f
        h_t = h.transpose(1, 2)  # [B, C, T]
        c = self.dw3(h_t) + self.dw5(h_t) + self.dw7(h_t)  # [B, C, T]
        out = self.pw(self.act(c.transpose(1, 2)))
        return (x + self.drop(out)) * mask_f


class BidirectionalGQA(nn.Module):
    """Pure-matmul bidirectional grouped-query attention (ONNX opset-17 friendly)."""

    def __init__(self, config: ByteGuardConfig) -> None:
        super().__init__()
        if config.d_model % config.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if config.n_heads % config.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.n_rep = config.n_heads // config.n_kv_heads
        self.head_dim = config.d_model // config.n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(config.d_model, config.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.n_heads * self.head_dim, config.d_model, bias=False)
        self.attn_drop = nn.Dropout(config.dropout)
        self.resid_drop = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        attn_bias: torch.Tensor,
    ) -> torch.Tensor:
        # x: [B, T, C], attn_bias: [B, 1, 1, T] with 0 for valid and -1e4 for pad
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = rope.apply_rotary(q, k)

        if self.n_rep > 1:
            k = k.unsqueeze(2).expand(bsz, self.n_kv_heads, self.n_rep, seq_len, self.head_dim)
            k = k.reshape(bsz, self.n_heads, seq_len, self.head_dim)
            v = v.unsqueeze(2).expand(bsz, self.n_kv_heads, self.n_rep, seq_len, self.head_dim)
            v = v.reshape(bsz, self.n_heads, seq_len, self.head_dim)

        if not torch.onnx.is_in_onnx_export():
            ctx = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_bias.to(q.dtype),
                dropout_p=self.attn_drop.p if self.training else 0.0,
            )  # [B, H, T, D]
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, T, T]
            scores = scores + attn_bias.to(scores.dtype)
            # Softmax in fp32 for numeric stability under FP16 AMP.
            probs = F.softmax(scores.float(), dim=-1).to(scores.dtype)
            probs = self.attn_drop(probs)
            ctx = torch.matmul(probs, v)  # [B, H, T, D]
        ctx = ctx.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        return self.resid_drop(self.o_proj(ctx))


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class TransformerBlock(nn.Module):
    def __init__(self, config: ByteGuardConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(config.d_model)
        self.attn = BidirectionalGQA(config)
        self.norm2 = RMSNorm(config.d_model)
        self.ffn = SwiGLU(config.d_model, config.d_ff, dropout=config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        attn_bias: torch.Tensor,
        mask_f: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), rope, attn_bias)
        x = x + self.ffn(self.norm2(x))
        return x * mask_f


class DualInjectionResistantPool(nn.Module):
    """Multi-head attention pooling + masked max-over-time pooling to resist dilution attacks.

    When use_dual_pooling=False (ablation), falls back to standard masked mean pooling.
    """

    def __init__(
        self,
        d_model: int,
        num_pool_heads: int = 4,
        use_dual_pooling: bool = True,
    ) -> None:
        super().__init__()
        self.use_dual_pooling = use_dual_pooling
        self.num_pool_heads = num_pool_heads
        if use_dual_pooling:
            self.attn_score = nn.Linear(d_model, num_pool_heads)
            self.attn_proj = nn.Linear(d_model * num_pool_heads, d_model)
            self.fuse_norm = RMSNorm(d_model * 2)
            self.fuse_proj = nn.Linear(d_model * 2, d_model)
        else:
            self.fuse_norm = RMSNorm(d_model)
            self.fuse_proj = nn.Linear(d_model, d_model)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, T, C], attention_mask: [B, T] (1 valid, 0 pad)
        mask_f = attention_mask.to(x.dtype).unsqueeze(-1)  # [B, T, 1]
        if not self.use_dual_pooling:
            denom = mask_f.sum(dim=1).clamp(min=1.0)  # [B, 1]
            mean_vec = (x * mask_f).sum(dim=1) / denom  # [B, C]
            pooled = F.silu(self.fuse_proj(self.fuse_norm(mean_vec)))
            weights = (mask_f.squeeze(-1) / denom).clamp(min=0.0)  # [B, T]
            return pooled, weights

        raw_scores = self.attn_score(x)  # [B, T, P]
        bias = (1.0 - mask_f) * _MASK_NEG_FILL
        attn_weights = F.softmax((raw_scores + bias).float(), dim=1).to(x.dtype)  # [B, T, P]
        # [B, P, T] @ [B, T, C] -> [B, P, C] -> [B, P * C]
        head_vecs = torch.matmul(attn_weights.transpose(1, 2), x)
        attn_vec = self.attn_proj(head_vecs.reshape(x.shape[0], -1))  # [B, C]

        max_input = x + (1.0 - mask_f) * _MASK_NEG_FILL
        max_vec = max_input.max(dim=1).values  # [B, C]

        fused = torch.cat((attn_vec, max_vec), dim=-1)  # [B, 2 * C]
        pooled = F.silu(self.fuse_proj(self.fuse_norm(fused)))  # [B, C]
        mean_attn_w = attn_weights.mean(dim=-1) * mask_f.squeeze(-1)  # [B, T]
        return pooled, mean_attn_w


class ByteGuardSLM(nn.Module):
    """Non-instruction byte-level bidirectional Transformer for scam & phishing detection."""

    def __init__(self, config: ByteGuardConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.byte_feat_emb = (
            ByteClassEmbedding(config.d_model) if config.use_byte_features else None
        )
        self.emb_drop = nn.Dropout(config.dropout)
        self.local_conv = (
            MultiScaleByteConv(config.d_model, dropout=config.dropout)
            if config.use_local_conv
            else None
        )
        head_dim = config.d_model // config.n_heads
        self.rope = RotaryEmbedding(head_dim, config.max_seq_len, theta=config.rope_theta)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.final_norm = RMSNorm(config.d_model)
        self.pool = DualInjectionResistantPool(
            d_model=config.d_model,
            num_pool_heads=config.num_pool_heads,
            use_dual_pooling=config.use_dual_pooling,
        )
        self.head_drop = nn.Dropout(config.dropout)
        self.scam_head = nn.Linear(config.d_model, 1)
        self.tag_head = nn.Linear(config.d_model, config.num_tags)
        self.saliency_head = nn.Linear(config.d_model, 1)
        # Fitted post-training on validation NLL for calibrated probabilities.
        self.register_buffer("temperature", torch.tensor(1.0, dtype=torch.float32))
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        # input_ids: [B, T], attention_mask: [B, T] (1 valid, 0 pad)
        seq_len = input_ids.shape[1]
        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Input length {seq_len} exceeds max_seq_len {self.config.max_seq_len}"
            )
        x = self.tok_emb(input_ids)  # [B, T, C]
        if self.byte_feat_emb is not None:
            x = x + self.byte_feat_emb(input_ids, x.dtype)
        mask_f = attention_mask.to(x.dtype).unsqueeze(-1)  # [B, T, 1]
        x = self.emb_drop(x) * mask_f

        if self.local_conv is not None:
            x = self.local_conv(x, mask_f)

        attn_bias = ((1.0 - attention_mask.to(x.dtype)) * _MASK_NEG_FILL).unsqueeze(1).unsqueeze(2)
        for block in self.blocks:
            x = block(x, self.rope, attn_bias, mask_f)
        x = self.final_norm(x) * mask_f

        pooled, attn_w = self.pool(x, attention_mask)
        h = self.head_drop(pooled)
        scam_logit = self.scam_head(h).squeeze(-1)  # [B]
        tag_logits = self.tag_head(h)  # [B, 6]

        # Combine learned token saliency with mean attention-pool weights; normalize to [0, 1].
        tok_sal = torch.sigmoid(self.saliency_head(x).squeeze(-1))  # [B, T]
        valid_len = attention_mask.sum(dim=1, keepdim=True).to(attn_w.dtype)  # [B, 1]
        raw_sal = (0.5 * tok_sal + 0.5 * (attn_w * valid_len).clamp(max=1.0)) * mask_f.squeeze(-1)
        max_sal = raw_sal.max(dim=1, keepdim=True).values.clamp(min=1e-6)
        byte_saliency = (raw_sal / max_sal) * mask_f.squeeze(-1)

        return {
            "scam_logit": scam_logit,
            "tag_logits": tag_logits,
            "byte_saliency": byte_saliency,
        }
