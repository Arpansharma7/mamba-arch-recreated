import torch
import torch.nn as nn
import torch.nn.functional as F
import time

# model block 
class MambaBlock(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(expand * d_model)

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(in_channels=self.d_inner, out_channels=self.d_inner, kernel_size=d_conv, groups=self.d_inner, padding=d_conv - 1)
        self.x_proj = nn.Linear(self.d_inner, self.d_state * 2 + self.d_inner, bias=False)
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner, bias=True)

        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A)) 
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x):
        batch, seq_len, _ = x.shape
        residual = x 
        
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)

        x = x.transpose(1, 2)
        x = self.conv1d(x)[:, :, :seq_len]
        x = x.transpose(1, 2)
        x = F.silu(x)

        x_dbl = self.x_proj(x)
        delta, B, C = x_dbl.split([self.d_inner, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(delta)) 

        A = -torch.exp(self.A_log) 

        y = torch.zeros_like(x)
        h = torch.zeros(batch, self.d_inner, self.d_state, device=x.device)

        for i in range(seq_len):
            dA = torch.exp(delta[:, i, :].unsqueeze(-1) * A)
            dB = delta[:, i, :].unsqueeze(-1) * B[:, i, :].unsqueeze(1)
            h = dA * h + dB * x[:, i, :].unsqueeze(-1)
            y[:, i, :] = torch.einsum('bds,bs->bd', h, C[:, i, :])

        y = y * F.silu(z)
        return self.out_proj(y) + residual 

# RMS NORM
class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

class MambaLM(nn.Module):
    def __init__(self, vocab_size, d_model=64, n_layers=2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([MambaBlock(d_model) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        x = self.embed(x)
        for layer in self.layers:
            x = layer(x)
        x = self.norm_f(x)
        return self.head(x)

# ustilizing cuda
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)
char_to_idx = {ch: i for i, ch in enumerate(chars)}
idx_to_char = {i: ch for i, ch in enumerate(chars)}

torch.save({'char_to_idx': char_to_idx, 'idx_to_char': idx_to_char, 'vocab_size': vocab_size}, 'vocab.pth')

data = torch.tensor([char_to_idx[c] for c in text], dtype=torch.long).to(device)
print(f"Loaded Shakespeare: {len(data)} chars, Vocab: {vocab_size}")

# training loop starts here  
model = MambaLM(vocab_size, d_model=128, n_layers=3).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)

batch_size = 16
seq_len = 128

print("Starting Shakespeare training...")
for epoch in range(1000):
    ix = torch.randint(0, len(data) - seq_len - 1, (batch_size,))
    inputs = torch.stack([data[i:i+seq_len] for i in ix])
    targets = torch.stack([data[i+1:i+seq_len+1] for i in ix])

    logits = model(inputs)
    loss = F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1))

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    if epoch % 50 == 0:
        print(f"Epoch {epoch} | Loss: {loss.item():.4f}")

# saving the model 
torch.save(model.state_dict(), 'mamba_shakespeare.pth')
print("Model saved to mamba_shakespeare.pth! You never have to train again.")