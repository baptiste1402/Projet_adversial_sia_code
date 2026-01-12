from torch import nn
import torch.nn.functional as F

class MLP(nn.Module):
  def __init__(self, in_features):
    super(MLP, self).__init__()
    self.fc1 = nn.Linear(in_features, 256)
    self.fc2 = nn.Linear(256, 2)

  def forward(self, x):
    x = F.relu(self.fc1(x))
    x = self.fc2(x)
    return x