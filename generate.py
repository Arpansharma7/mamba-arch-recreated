import torch
import torch.nn as nn
import torch.nn.functional as F

# copy classes from train.py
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


device = 'cuda' if torch.cuda.is_available() else 'cpu'
vocab_data = torch.load('vocab.pth')
char_to_idx = vocab_data['char_to_idx']
idx_to_char = vocab_data['idx_to_char']
vocab_size = vocab_data['vocab_size']


model = MambaLM(vocab_size, d_model=128, n_layers=3).to(device)
model.load_state_dict(torch.load('mamba_shakespeare.pth', map_location=device))
model.eval()
print("Brain loaded!")

# Generate Text ---
context = ""       #you can enter the context here 
print(f"\nStarting prompt: {context}")
context_idx = torch.tensor([[char_to_idx[c] for c in context]], dtype=torch.long).to(device)

with torch.no_grad():
    for _ in range(500):
        logits = model(context_idx)
        
        temp = 0.7 
        probs = F.softmax(logits[:, -1, :] / temp, dim=-1)
        
        next_idx = torch.multinomial(probs, num_samples=1)
        context_idx = torch.cat([context_idx, next_idx], dim=1)

generated = ''.join([idx_to_char[i.item()] for i in context_idx[0]])
print("\n--- GENERATED SHAKESPEARE ---")
print(generated)