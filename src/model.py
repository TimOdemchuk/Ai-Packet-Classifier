import torch
from torch import nn

class packetClassifier(nn.Module):
    def __init__(self, inputSize):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(inputSize, 128), # we will take all packet features and make them around 128
            nn.ReLU(), # lets ai learn from non straight line patterns
            nn.Linear(128, 64), # shrink 128 to 64
            nn.ReLU(),
            nn.Linear(64,2), # give 2 scores (logit) aka score for normal and attack
        )

    def forward(self,x):
        return self.net(x)# we will pass the input through the 3 layers and it will give us 2 scores