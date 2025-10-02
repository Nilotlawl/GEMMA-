import torch 
import torch.nn as nn
from typing import List, Tuple, Dict, Optional 
import math


class GemmaConfig:
    def __init__(
        self,
        vocab_size: int, 
        max_position_embeddings: int,
        num_hidden_layers: int, 
        num_attention_heads:int, 
        num_key_value_heads: int,
        hidden_size: int,
        intermediate_size: int,
        head_dim: int,
        rms_norm_eps: float, 
        attention_bias: bool, 
        rope_theta: int, 
        attention_dropout: float,
        pad_token_id: int, 
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.head_dim = head_dim
        self.rms_norm_eps = rms_norm_eps
        self.attention_bias = attention_bias
        self.rope_theta = rope_theta
        self.attention_dropout = attention_dropout
        self.pad_token_id = pad_token_id

#implements Rotary position embeddings (RoPE), allowing the attention mechanism to be aware of token positions in a more flexible way than classical positional encodings.
class GemmaRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_position_embeddings: int, base: int ):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        inv_freq = 1.0 / ( self.base ** (torch.arange(0, self.dim, 2, dtype=torch.int64).float() / self.dim) )            
    @torch.no_grad() # decorator which disables gradient calculation
    def forward(
        self, x : torch.Tensor, position_ids: torch.Tensor)-> Tuple[torch.Tensor, torch.Tensor]:
        self.inv_freq.to(x.device)
        
        inv_freq_expanded = (
            self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        )
    def rotate_half()
    
    def apply_rotarry_pos_emb()
    
    class KVCache: 
        
        