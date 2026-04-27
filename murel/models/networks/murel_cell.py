from copy import deepcopy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import block
from .pairwise import Pairwise

class MuRelCell(nn.Module):

    def __init__(self,
            residual=False,
            fusion={},
            pairwise={}):
        super(MuRelCell, self).__init__()
        self.residual = residual
        self.fusion = fusion
        self.pairwise = pairwise
        #
        self.fusion_module = block.factory_fusion(self.fusion)
        if self.pairwise:
            self.pairwise_module = Pairwise(**pairwise)

    def forward(self, q_expand, mm, coords=None):
        pass

    def process_fusion(self, q, mm):
        pass
