import torch
import torch.nn as nn
import torch.nn.functional as F
import block


class Pairwise(nn.Module):

    def __init__(self,
            residual=True,
            fusion_coord={},
            fusion_feat={},
            agg={}):
        super(Pairwise, self).__init__()
        self.residual = residual
        self.fusion_coord = fusion_coord
        self.fusion_feat = fusion_feat
        self.agg = agg
        #
        if self.fusion_coord:
            self.f_coord_module = block.factory_fusion(self.fusion_coord)
        if self.fusion_feat:
            self.f_feat_module = block.factory_fusion(self.fusion_feat)
        #
        self.buffer = None

    def set_buffer(self):
        pass

    def forward(self, mm, coords=None):
        pass
