import torch
import torch.nn as nn
import torch.nn.functional as Fn


class CausalDilatedLayer(nn.Module):
    def __init__(self,d,F):
        super().__init__()
        self.d = d
        self.conv = nn.Conv1d(in_channels=F,out_channels=F,kernel_size=3,dilation=d)
        self.conv1x1 = nn.Conv1d(in_channels=F, out_channels=F, kernel_size=1)
        self.dropout = nn.Dropout(0.5)

    def forward(self,x):
        out = Fn.pad(x,(2*self.d,0))
        out = self.conv(out)
        out = torch.relu(out)
        out = self.conv1x1(out)
        out = self.dropout(out)
        return out + x #residual connection

class SSTCN(nn.Module):
    def __init__(self, D, F=64, L=10, C=46):
        super().__init__()
        self.conv_in = nn.Conv1d(in_channels=D,out_channels=F,kernel_size=1)    # D -> F 
        self.layers = nn.ModuleList(
            [CausalDilatedLayer(2**l, F) for l in range(L)]
        )
        self.conv_out = nn.Conv1d(in_channels=F,out_channels=C,kernel_size=1)     # F -> C

    def forward(self, x):                # x : (B, D, T)
        out = self.conv_in(x)
        for layer in self.layers:
            out = layer(out)
        out = self.conv_out(out)
        return out                    # (B, C, T)
if __name__ == "__main__":
    layer = CausalDilatedLayer(4, 64)
    x = torch.randn(1, 64, 100)
    print(layer(x).shape)    

    model = SSTCN(D=2048)
    print(model(torch.randn(1, 2048, 100)).shape)