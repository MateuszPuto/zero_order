import torch
import torch.nn as nn
import time
from datasets import load_dataset

class SubspaceIterSecantSGDOptimizer:
    """
    Ultra-Optimized Global Secant Optimizer:
    - Uses incremental Subspace Iteration (Power Iteration + QR) 
      instead of full eigh to extract the top-k principal vectors.
    - Operates at O(m^2 k) complexity instead of O(m^3).
    - Features lazy update scheduling (`update_freq = 10`).
    """
    def __init__(self, model, m_sketch=128, k_subspace=16, beta=0.9, alpha=1.0, lr=0.01, update_freq=10):
        self.model = model
        self.m_sketch = m_sketch
        self.k_subspace = k_subspace
        self.beta = beta
        self.alpha = alpha
        self.lr = lr
        self.update_freq = update_freq
        
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.total_params = sum(p.numel() for p in self.params)
        self.actual_m = min(m_sketch, self.total_params)
        self.k = min(k_subspace, self.actual_m)
        
        device = next(model.parameters()).device
        self.Sigma = torch.zeros(self.actual_m, self.actual_m, device=device)
        
        # Initialize orthogonal subspace Phi directly on device
        gen = torch.Generator(device=device).manual_seed(42)
        initial_Phi = torch.randn(self.actual_m, self.k, generator=gen, device=device)
        self.Phi, _ = torch.linalg.qr(initial_Phi)
        
        self.initialized = False
        self.prev_params = [p.detach().clone() for p in self.params]
        self.prev_grads = [None for _ in self.params]
        
        self.cached_U_parts = []
        self.cached_A_diag = None
        self.global_step = 0

    def _get_parameter_sketch(self, p, param_offset, actual_m, device):
        n = p.numel()
        gen = torch.Generator(device=device)
        gen.manual_seed(1000 + param_offset)
        return torch.randn(actual_m, n, generator=gen, device=device) / (actual_m ** 0.5)

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()

    def step(self):
        self.global_step += 1
        device = next(self.model.parameters()).device
        
        curr_params = [p.detach() for p in self.params]
        curr_grads = [p.grad.detach() if p.grad is not None else torch.zeros_like(p) for p in self.params]
        
        # 1. Update Covariance Matrix Sigma cheaply via temporal differences
        if all(g is not None for g in self.prev_grads):
            y_sketch = torch.zeros(self.actual_m, device=device)
            param_offset = 0
            
            for i, p in enumerate(self.params):
                dw = (curr_params[i] - self.prev_params[i]).view(-1)
                dg = (curr_grads[i] - self.prev_grads[i]).view(-1)
                
                if dw.norm() > 1e-8 and dg.norm() > 1e-8:
                    S_i = self._get_parameter_sketch(p, param_offset, self.actual_m, device)
                    y_sketch.add_(S_i @ dg)
                param_offset += p.numel()
            
            if y_sketch.norm() > 1e-8:
                if not self.initialized:
                    self.Sigma = torch.outer(y_sketch, y_sketch)
                    self.initialized = True
                else:
                    self.Sigma.mul_(self.beta).add_(torch.outer(y_sketch, y_sketch), alpha=(1 - self.beta))
                
                # LAZY SUBSPACE ITERATION UPDATE (Replaces full eigh)
                if self.global_step % self.update_freq == 0 or not self.cached_U_parts:
                    # Fast power iteration step: Y = Sigma @ Phi
                    Y = self.Sigma @ self.Phi
                    # Orthonormalize via QR
                    self.Phi, _ = torch.linalg.qr(Y)
                    
                    # Approximate Rayleigh quotient eigenvalues for the active subspace
                    Lambda = torch.diagonal(self.Phi.t() @ self.Sigma @ self.Phi)
                    Lambda = torch.clamp(Lambda, min=1e-4)
                    
                    self.cached_A_diag = torch.clamp((1.0 / (Lambda + 1e-3)) - 1.0, min=-0.5, max=0.5)
                    
                    # Project global subspace back to parameter blocks
                    self.cached_U_parts = []
                    param_offset = 0
                    for i, p in enumerate(self.params):
                        S_i = self._get_parameter_sketch(p, param_offset, self.actual_m, device)
                        self.cached_U_parts.append(S_i.t() @ self.Phi)
                        param_offset += p.numel()

        # Save current state for next step's temporal difference
        for i in range(len(self.params)):
            self.prev_params[i] = curr_params[i].clone()
            self.prev_grads[i] = curr_grads[i].clone()

        # 2. Apply Preconditioning & SGD Update
        param_offset = 0
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            
            g_base = p.grad.detach()
            g_flat = g_base.view(-1)
            
            if self.cached_U_parts and len(self.cached_U_parts) > i and self.cached_U_parts[i] is not None:
                U_i = self.cached_U_parts[i]
                A_diag = self.cached_A_diag
                
                U_T_g = U_i.t() @ g_flat
                scaled_U_T_g = U_T_g * A_diag
                g_tilde_flat = g_flat + (U_i @ scaled_U_T_g)
                
                g_final_flat = (1.0 - self.alpha) * g_flat + self.alpha * g_tilde_flat
            else:
                g_final_flat = g_flat
            
            p.data.add_(g_final_flat.view(p.shape), alpha=-self.lr)
            param_offset += p.numel()



class LightByteLM(nn.Module):
    def __init__(
        self,
        vocab_size=256,
        d_model=128,
        n_heads=4,
        n_layers=4,
        max_seq_len=512,
        dropout=0.0
    ):
        super().__init__()

        assert d_model % n_heads == 0

        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_seq_len, d_model)

        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True
            )
            for _ in range(n_layers)
        ])

        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, x):
        B, T = x.shape

        positions = torch.arange(T, device=x.device)

        h = self.embed(x) + self.pos_embed(positions)

        mask = torch.triu(
            torch.ones(T, T, device=x.device, dtype=torch.bool),
            diagonal=1
        )

        for block in self.blocks:
            h = block(h, src_mask=mask, is_causal=True)

        h = self.norm(h)

        return self.head(h)


def generate_infinite_batches(seq_len, batch_size):
    dataset = load_dataset("HuggingFaceFW/fineweb", name="sample-10BT", split="train", streaming=True)
    buffer = bytearray()
    chunk_len = (seq_len + 1) * batch_size
    for sample in dataset:
        buffer.extend(sample["text"].encode("utf-8", errors="ignore"))
        while len(buffer) >= chunk_len:
            chunk = buffer[:chunk_len]
            del buffer[:chunk_len]
            data_tensor = torch.tensor(list(chunk), dtype=torch.long).reshape(batch_size, seq_len + 1)
            yield data_tensor[:, :-1], data_tensor[:, 1:]


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    seq_len = 256
    batch_size = 64
    time_budget_seconds = 120.0
    criterion = nn.CrossEntropyLoss()

    # --- 1. Baseline Adam ---
    torch.manual_seed(42)
    model_adam = LightByteLM(vocab_size=256, d_model=128).to(device)
    optimizer_adam = torch.optim.Adam(model_adam.parameters(), lr=0.001)

    print(f"\n--- Training Baseline Adam for {time_budget_seconds}s ---")
    adam_losses = []
    adam_steps = 0
    start_time = time.time()
    
    batch_gen = generate_infinite_batches(seq_len, batch_size)
    while (time.time() - start_time) < time_budget_seconds:
        x, y = next(batch_gen)
        x, y = x.to(device), y.to(device)
        optimizer_adam.zero_grad()
        loss = criterion(model_adam(x).reshape(-1, 256), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model_adam.parameters(), max_norm=1.0)
        optimizer_adam.step()
        
        adam_losses.append(loss.item())
        adam_steps += 1

    adam_final_loss = sum(adam_losses[-20:]) / 20 if len(adam_losses) >= 20 else sum(adam_losses) / len(adam_losses)

    # --- 2. Subspace Iteration Secant Optimizer ---
    torch.manual_seed(42)
    model_subspace = LightByteLM(vocab_size=256, d_model=128).to(device)
    optimizer_subspace = SubspaceIterSecantSGDOptimizer(model_subspace, m_sketch=128, k_subspace=16, lr=0.01, update_freq=10)

    print(f"\n--- Training Subspace Iteration Secant for {time_budget_seconds}s ---")
    subspace_losses = []
    subspace_steps = 0
    start_time = time.time()
    
    batch_gen = generate_infinite_batches(seq_len, batch_size)
    while (time.time() - start_time) < time_budget_seconds:
        x, y = next(batch_gen)
        x, y = x.to(device), y.to(device)
        optimizer_subspace.zero_grad()
        loss = criterion(model_subspace(x).reshape(-1, 256), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model_subspace.parameters(), max_norm=1.0)
        optimizer_subspace.step()
        
        subspace_losses.append(loss.item())
        subspace_steps += 1

    subspace_final_loss = sum(subspace_losses[-20:]) / 20 if len(subspace_losses) >= 20 else sum(subspace_losses) / len(subspace_losses)

    # --- Results ---
    print("\n==========================================")
    print(f"WALL-CLOCK TIME BENCHMARK ({time_budget_seconds}s Budget - Subspace Iteration)")
    print("==========================================")
    print(f"Baseline Adam:")
    print(f"  - Completed Steps: {adam_steps}")
    print(f"  - Final Loss:      {adam_final_loss:.4f}")
    print(f"Subspace Iteration Secant (freq=10):")
    print(f"  - Completed Steps: {subspace_steps}")
    print(f"  - Final Loss:      {subspace_final_loss:.4f}")
    print("==========================================")
