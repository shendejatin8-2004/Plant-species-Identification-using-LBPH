



# Libraries
import numpy
import torch
import torch.nn as NN
import torch.nn.functional as  FN
from torchsummary import summary

class ann_model(NN.Module):
    def __init__(self, in_channels, out_channels):
        super(ann_model, self).__init__()
        
        # Fully Connected Layers [ANN]
        self.lin1 = NN.Linear(in_channels, 1024)
        self.lin2 = NN.Linear(1024, 64)
        self.lin3 = NN.Linear(64, out_channels)

        # Activation Functions
        self.softmax = NN.Softmax(dim=1)
        self.sigmoid = NN.Sigmoid()

    def forward(self, x):
        y = FN.relu(self.lin1(x))    # 
        y = FN.relu(self.lin2(y))    # 
        y = self.sigmoid(self.lin3(y)) # 
        y = self.softmax(y.view(-1, 11))     # Classification Probability Distributions
        return(y)
