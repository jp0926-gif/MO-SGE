"""STL architecture with the stage-weighted quantile loss from the study code."""
import numpy as np
import torch
from .stl import TFT as _STL, QuantileLoss


class WeightedSTL(_STL):
    """Use StageWeightedQuantileLoss when fitting this unchanged STL architecture."""
    pass


class StageWeightedQuantileLoss(QuantileLoss):
    def __init__(self,quantiles,alpha_low,alpha_mid,alpha_high):
        super().__init__(quantiles);self.weights=(alpha_low,alpha_mid,alpha_high)
    def forward(self,preds,target):
        losses=[]
        for i,q in enumerate(self.quantiles):
            errors=target-preds[:,:,i]
            losses.append(torch.max((q-1)*errors,q*errors).unsqueeze(1))
        per_sample=torch.sum(torch.cat(losses,dim=2),dim=2)
        w=torch.where(target<=float(np.log10(1001)),self.weights[0],torch.where(target<=float(np.log10(10001)),self.weights[1],self.weights[2]))
        assert per_sample.shape==w.shape
        return torch.mean(per_sample*w)


TFT = WeightedSTL
__all__ = ["WeightedSTL", "TFT", "StageWeightedQuantileLoss"]

