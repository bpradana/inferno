from torch import nn


class ToyModel(nn.Module):
    def __init__(self):
        super(ToyModel, self).__init__()
        self.linear = nn.Linear(4, 2)

    def forward(self, tokens):
        return {"probs": self.linear(tokens)}


def load_model(device="cpu"):
    model = ToyModel().to(device)
    model.eval()
    return model
