
# Libraries
import os
import numpy as np
import torch
import torch.nn as nn
from torchsummary import summary
import nn_arch
import lbph

# Paths to files/dirs
data_folder_path = 'data/'
model_path       = data_folder_path + 'model/PSC_MODEL_CEL.pt'

# Labels
labels = [
'Alstonia_Scholaris',
'Arjun',
'Bael',
'Chinar',
'Gauva',
'Jamun',
'Jatropha',
'Lemon',
'Mango',
'Pomegranate',
'Pongamia_Pinnata']

# Hyper Parameters
in_channels   = (4*4*128)
out_channels  = 11

# ANN Arch. Object        
NET = nn_arch.ann_model(in_channels, out_channels).to('cpu')

# Load model if exists
if(os.path.exists(model_path)):
    NET = torch.load(model_path, map_location='cpu')
    print('MODEL LOADED')
else:
    raise(FileNotFoundError)

# Show model summary
def print_model_summary():
    summary(NET)

# Function to get prediction
def predict(x):
    lbp, lbp_hist = lbph.get_lbph(x, 4, 4, 128)
    xx = torch.FloatTensor(lbp_hist)
    pred = NET.forward(xx)
    pred = pred.detach().numpy()[0]
    return(labels[np.argmax(pred)], np.argmax(pred), pred)
