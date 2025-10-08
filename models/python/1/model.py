import torch


class ToyModel:
    def __init__(self, device=None):
        self.device = torch.device(device or "cpu")

    def eval(self):
        return self

    def __call__(self, tokens, mask=None):
        tokens = tokens.to(self.device, dtype=torch.float32)
        if mask is not None:
            mask = mask.to(self.device, dtype=torch.float32)
            tokens = tokens * mask

        total = tokens.sum(dim=1, keepdim=True)
        clamp_total = torch.clamp(total, min=1e-6)
        probs = torch.where(clamp_total > 0, tokens / clamp_total, torch.zeros_like(tokens))

        return {"probs": probs, "total": total}
