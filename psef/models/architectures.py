import torch
import torch.nn as nn


def init_last_linear_constant_output(module, bias_value=0.0):
    """Make a module initially output a constant while keeping hidden layers random."""
    for layer in reversed(list(module.modules())):
        if isinstance(layer, nn.Linear):
            nn.init.constant_(layer.weight, 0.0)
            if layer.bias is not None:
                nn.init.constant_(layer.bias, bias_value)
            return layer
    return None

class Simple_MLP(nn.Module):
    def __init__(self, d_input, d_output, latent_dim=64, num_hidden_layers=2):
        super(Simple_MLP, self).__init__()
        self.d_input = d_input
        self.d_output = d_output
        self.latent_dim = latent_dim
        self.num_hidden_layers = num_hidden_layers

        layers = []
        layers.append(nn.Linear(d_input, latent_dim))
        layers.append(nn.ReLU())

        for _ in range(num_hidden_layers):
            layers.append(nn.Linear(latent_dim, latent_dim))
            layers.append(nn.ReLU())

        layers.append(nn.Linear(latent_dim, d_output))

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)

class NaiveNetwork(nn.Module):
    def __init__(self, d):
        super(NaiveNetwork, self).__init__()
        self.d = d

    def forward(self, v):
        return torch.zeros(v.shape[0], self.d).to(v.device)


class MAB(nn.Module):
    """
    Multihead Attention Block (MAB)
    """
    def __init__(self, dim_Q, dim_KV, num_heads, freeze_WQ=False):
        super(MAB, self).__init__()
        self.dim_V = dim_Q  # Output dimension matches the query dimension
        self.num_heads = num_heads
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=self.dim_V,
            num_heads=num_heads,
            batch_first=True
        )
        self.ln1 = nn.LayerNorm(self.dim_V)
        self.ln2 = nn.LayerNorm(self.dim_V)
        self.ffn = nn.Sequential(
            nn.Linear(self.dim_V, self.dim_V),
            nn.ReLU(),
            nn.Linear(self.dim_V, self.dim_V)
        )
        self.freeze_WQ = freeze_WQ
        if self.freeze_WQ:
            self._freeze_WQ()

    def _freeze_WQ(self):
        # Get the in_proj_weight parameter
        in_proj_weight = self.multihead_attn.in_proj_weight
        embed_dim = self.multihead_attn.embed_dim
        # Set W_Q to the identity matrix
        with torch.no_grad():
            in_proj_weight[:embed_dim, :] = torch.eye(embed_dim)
        # Register a backward hook to zero out gradients for W_Q
        def hook(grad):
            grad[:embed_dim, :] = 0
            return grad
        in_proj_weight.register_hook(hook)
        # Handle the bias term if it exists
        if self.multihead_attn.in_proj_bias is not None:
            in_proj_bias = self.multihead_attn.in_proj_bias
            with torch.no_grad():
                in_proj_bias[:embed_dim] = 0
            # Register a backward hook for the bias
            def bias_hook(grad):
                grad[:embed_dim] = 0
                return grad
            in_proj_bias.register_hook(bias_hook)

    def forward(self, Q, K):
        # Q, K: [batch_size, N, dim_V]
        Q_norm = self.ln1(Q)
        K_norm = self.ln1(K)
        # Skip returning attention weights to reduce overhead and unlock
        # optimized SDPA paths in recent PyTorch versions.
        attn_output = self.multihead_attn(
            Q_norm,
            K_norm,
            K_norm,
            need_weights=False
        )[0]
        H = Q + attn_output  # Residual connection
        H_norm = self.ln2(H)
        H = H + self.ffn(H_norm)  # Residual connection
        return H

class SAB(nn.Module):
    """
    Self-Attention Block (SAB)
    """
    def __init__(self, dim_in, dim_out, num_heads):
        super(SAB, self).__init__()
        self.mab = MAB(dim_in, dim_in, num_heads)
        self.fc = nn.Linear(dim_in, dim_out)

    def forward(self, X):
        H = self.mab(X, X)
        return self.fc(H)

class PMA(nn.Module):
    """
    Pooling by Multihead Attention (PMA)
    """
    def __init__(self, dim, num_heads, num_seeds, freeze_WQ=False):
        super(PMA, self).__init__()
        self.S = nn.Parameter(torch.randn(1, num_seeds, dim))  # Seed vectors
        self.mab = MAB(dim, dim, num_heads, freeze_WQ)

    def forward(self, X):
        batch_size = X.size(0)
        S = self.S.expand(batch_size, -1, -1)  # [batch_size, num_seeds, dim]
        return self.mab(S, X)

class SetTransformer(nn.Module):
    """
    Set Transformer main model with customizable number of SAB layers.
    """
    def __init__(self, input_dim, num_heads, num_inds, output_dim, hidden_dim, num_layers=2, freeze_WQ=False):
        super(SetTransformer, self).__init__()
        # Input embedding layer
        self.embedding = nn.Linear(input_dim, hidden_dim)
        # Self-attention encoder blocks
        self.enc = nn.Sequential(
            *[SAB(hidden_dim, hidden_dim, num_heads) for _ in range(num_layers)]
        )
        # Pooling layer
        self.pma = PMA(hidden_dim, num_heads, num_inds, freeze_WQ)
        # Self-attention decoder blocks
        self.dec = nn.Sequential(
            *[SAB(hidden_dim, hidden_dim, num_heads) for _ in range(num_layers)]
        )
        # Output layer
        self.fc_out = nn.Linear(hidden_dim * num_inds, output_dim)

    def forward(self, X):
        # X: [batch_size, N, input_dim]
        H = self.embedding(X)
        H = self.enc(H)
        H = self.pma(H)
        H = self.dec(H)
        H = H.view(H.size(0), -1)  # Flatten
        output = self.fc_out(H)
        return output


__all__ = ["Simple_MLP", "NaiveNetwork", "MAB", "SAB", "PMA", "SetTransformer", "init_last_linear_constant_output"]
