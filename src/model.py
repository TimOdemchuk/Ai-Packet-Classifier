import torch
from torch import nn

class packetClassifier(nn.Module):
    def __init__(self, inputSize):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(inputSize, 64), # we will take all packet features and make them around 64
            nn.ReLU(), # lets ai learn from non straight line patterns
            nn.Linear(64, 32), # shrink 64 to 32
            nn.ReLU(),
            nn.Linear(32, 2), # give 2 scores (logit) aka score for normal and attack
        )

    def forward(self,x):
        return self.net(x)# we will pass the input through the 3 layers and it will give us 2 scores