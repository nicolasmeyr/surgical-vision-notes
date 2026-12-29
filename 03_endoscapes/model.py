#Here I replace the last layer of ResNet50 by a linear layer 2048 --> 3

import torch 
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights

def build_model(freeze: bool):
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2) #about 100MB
    #the last layer is called "fc"
    if freeze:
        for p in model.parameters():
            p.requires_grad = False                         #freezes the parameter
    model.fc = nn.Linear(in_features=2048,out_features=3)   #a parameter is unfrozen by default
    return model

if __name__ == "__main__":
    model = build_model(freeze=True)
    batch = torch.randn(2, 3, 224, 399)
    y = model(batch)
    assert y.shape == (2,3)
    trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable_parameters == 3*2048 + 3
    print("shape and freeze OK")
