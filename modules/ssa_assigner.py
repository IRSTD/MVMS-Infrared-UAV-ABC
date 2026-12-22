"""Experimental adaptation of Ultralytics TaskAlignedAssigner (AGPL-3.0).

SSA changes the alignment exponent for small, sparsely supported, low-quality GTs.
It does not add anchors outside boxes, change top-k, or replace localization loss.
This implementation is a research hypothesis, not a verified novelty claim.
"""
import torch
from ultralytics.utils.tal import TaskAlignedAssigner


class ScaleSupportAssigner(TaskAlignedAssigner):
    def __init__(self, native, minimum_stride, strength=0.5):
        super().__init__(topk=native.topk,num_classes=native.num_classes,
                         alpha=native.alpha,beta=native.beta,eps=native.eps)
        if not 0<=strength<=0.5:raise ValueError('SSA strength must be in [0,0.5]')
        self.strength=float(strength)
        self.reference_side=4.0*float(minimum_stride)
        self.progress=0.0
        self.calls=0
        self.modified_calls=0

    def get_box_metrics(self,pd_scores,pd_bboxes,gt_labels,gt_bboxes,mask_gt,*args,**kwargs):
        native,overlaps=super().get_box_metrics(pd_scores,pd_bboxes,gt_labels,gt_bboxes,mask_gt,*args,**kwargs)
        self.calls+=1
        if self.strength==0 or self.progress==0:return native,overlaps
        inside=mask_gt.bool()
        count=inside.sum(-1,keepdim=True).float()
        side=(gt_bboxes[...,2:]-gt_bboxes[...,:2]).clamp_min(0).amax(-1,keepdim=True).float()
        # No change for normal-sized objects or GTs with at least top-k candidates.
        scale_need=(1-side/self.reference_side).clamp(0,1)
        support_need=(1-count/float(self.topk)).clamp(0,1)
        quality=overlaps.float().amax(-1,keepdim=True).clamp(0,1)
        gate=self.strength*self.progress*scale_need*support_need*(1-quality)
        eligible=(gate>0)&(count>0)
        if not bool(eligible.any()):return native,overlaps
        labels=gt_labels.squeeze(-1).long().clamp(0,self.num_classes-1)
        scores=pd_scores.float().transpose(1,2).gather(1,labels.unsqueeze(-1).expand(-1,-1,pd_scores.shape[1]))
        beta_effective=self.beta*(1-gate)
        # Zero overlap remains zero. No artificial quality floor or target inflation.
        modified=scores.clamp(0,1).pow(self.alpha)*overlaps.float().clamp(0,1).pow(beta_effective)
        modified=modified*inside
        # Keep the native metric dtype and preserve all ineligible GT metric values.
        aligned=torch.where(eligible,modified.to(native.dtype),native)
        if torch.equal(aligned,native):return native,overlaps
        self.modified_calls+=1
        return aligned,overlaps


def install(network,strength):
    criterion=getattr(network,'criterion',None)
    if criterion is None:criterion=network.init_criterion();network.criterion=criterion
    if hasattr(criterion,'assigner_aux'):
        raise RuntimeError('当前包仅支持单个TAL分配器，不支持辅助检测头')
    if type(criterion.assigner) is not TaskAlignedAssigner:
        raise RuntimeError('分配器不是原生TaskAlignedAssigner；请勿与其他损失/分配补丁同时启用')
    if bool(getattr(criterion,'use_sclr',False)):
        raise RuntimeError('模型仍启用了SCLR，请使用原始A+B YAML')
    original=criterion.assigner
    replacement=ScaleSupportAssigner(original,float(network.model[-1].stride.min()),strength)
    criterion.assigner=replacement
    return criterion,original,replacement
