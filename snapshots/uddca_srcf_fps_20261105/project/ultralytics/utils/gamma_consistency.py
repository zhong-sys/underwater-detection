"""Training-only Gamma dual-view supervision; original Detect and TAL are unchanged."""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from ultralytics.utils import RANK
from ultralytics.utils.loss import v8DetectionLoss

AUX_MODES = {'dual_aux_full', 'dual_aux_cls'}
MODES = {'off', 'dual_sup', 'dual_cons'} | AUX_MODES


def consistency_terms(z0,z1,box0_pixels,box1_pixels,stride,fg0,fg1,gt0,gt1,scores0,scores1):
    """Symmetric Bernoulli JS and stride-normalized SmoothL1; both prediction graphs remain live."""
    with torch.autocast(device_type=z0.device.type,enabled=False):
        mask=(fg0.bool() & fg1.bool() & (gt0==gt1)).detach()
        q=((scores0.float().sum(-1)+scores1.float().sum(-1))*.5).detach()[mask]
        denominator=q.sum()
        denominator=torch.where(denominator>0,denominator,torch.ones_like(denominator))
        # log-sigmoid represents [p,1-p] stably, independently for EVERY class; no class softmax.
        a=z0.float()[mask];b=z1.float()[mask]
        logp0=torch.stack((F.logsigmoid(a),F.logsigmoid(-a)),dim=-1)
        logp1=torch.stack((F.logsigmoid(b),F.logsigmoid(-b)),dim=-1)
        logm=torch.logaddexp(logp0,logp1)-math.log(2.)
        js=(.5*(logp0.exp()*(logp0-logm)).sum(-1)+.5*(logp1.exp()*(logp1-logm)).sum(-1)).mean(-1).clamp_min(0)
        scales=stride.float().reshape(1,-1,1).expand(z0.shape[0],-1,1)[mask]
        delta=(box0_pixels.float()[mask]-box1_pixels.float()[mask])/scales
        dbox=F.smooth_l1_loss(delta,torch.zeros_like(delta),beta=1.,reduction='none').mean(-1)
        # Empty masks / zero quality retain a finite zero connected to ALL four live predictions.
        zero=sum(x.float().sum()*0 for x in (z0,z1,box0_pixels,box1_pixels))
        return (q*js).sum()/denominator+zero,(q*dbox).sum()/denominator+zero,mask,q


class GammaDualDetectionLoss(v8DetectionLoss):
    """Original criterion with opt-in capture of its own decode/assignment, not a replacement TAL."""
    def __init__(self,model):
        super().__init__(model)
        h=model.args
        self.consistency_mode=h.consistency_mode
        if self.consistency_mode not in MODES-{'off'}:
            raise ValueError('Gamma criterion requires an enabled dual-view mode')
        self.gamma_min=float(h.gamma_min);self.gamma_max=float(h.gamma_max)
        self.consistency_lambda=float(h.consistency_lambda)
        self.cls_enabled=bool(h.consistency_cls);self.box_enabled=bool(h.consistency_box)
        if self.consistency_mode in AUX_MODES and (self.cls_enabled or self.box_enabled):
            raise ValueError('Auxiliary-supervision experiments require both consistency switches false')
        if (self.gamma_min,self.gamma_max,self.consistency_lambda)!=(.8,1.25,.1):
            raise ValueError('First-round protocol fixes gamma_min=.8, gamma_max=1.25, consistency_lambda=.1')
        if (h.compile or self.cls_loss_type!='bce' or self.fps_enabled or self.cdpa_enabled or self.high_iou_enabled
            or getattr(model,'end2end',False) or getattr(model,'class_weights',None) is not None
            or model.yaml.get('input_processor','none')!='none'
            or any(getattr(model,k,None) is not None for k in ('uapc','pdc_lr','unit_module'))):
            raise ValueError('Gamma protocol requires native BCE/CIoU/DFL/TAL, compile=False, no frontend/extras')
        self.gamma_seed=int(h.consistency_seed)+max(RANK,0)
        self.gamma_rng=torch.Generator(device='cpu').manual_seed(self.gamma_seed)
        self.gamma_draws=0;self._capture=False;self._decoded=None
        self.debug=False;self.last_debug=None;self.last_dual_stats={}

    def __getstate__(self):
        # PyTorch 1.13 Generators cannot be pickled/deepcopied (including EMA after validation).
        state=self.__dict__.copy()
        state['_gamma_generator_state']=state.pop('gamma_rng').get_state().clone()
        return state

    def __setstate__(self,state):
        state=state.copy()
        generator_state=state.pop('_gamma_generator_state')
        self.__dict__.update(state)
        self.gamma_rng=torch.Generator(device='cpu')
        self.gamma_rng.set_state(generator_state.cpu())

    def rng_state(self):
        return dict(seed=self.gamma_seed,draws=self.gamma_draws,state=self.gamma_rng.get_state().clone())

    def restore_rng(self,state):
        if int(state['seed'])!=self.gamma_seed:raise ValueError('Gamma RNG seed/rank mismatch on resume')
        self.gamma_rng.set_state(state['state'].cpu());self.gamma_draws=int(state['draws'])

    def sample_gamma(self,batch,device):
        u=torch.rand(batch,generator=self.gamma_rng,dtype=torch.float32)
        self.gamma_draws+=batch
        return (math.log(self.gamma_min)+u*(math.log(self.gamma_max)-math.log(self.gamma_min))).exp().to(device).view(-1,1,1,1)

    def bbox_decode(self,anchor_points,pred_dist):
        decoded=super().bbox_decode(anchor_points,pred_dist)
        if self._capture:self._decoded=decoded
        return decoded

    def loss(self,preds,batch):
        # Single-view validation: exactly the original loss; zeros are LOG placeholders only.
        objective,items=super().loss(preds,batch)
        return objective,torch.cat((items,items.new_zeros(3)))

    def view_loss(self,preds,batch):
        self._capture=True
        try:assigned,unscaled,items=super().get_assigned_targets_and_loss(preds,batch)
        finally:self._capture=False
        fg,gt,_,anchors,stride=assigned
        context=dict(fg=fg.detach().bool(),gt=gt.detach().long(),quality=self.last_target_scores_raw.detach(),
            logits=preds['scores'].permute(0,2,1),boxes_pixels=self._decoded.float()*stride.float(),
            anchors=anchors,stride=stride)
        self._decoded=None
        return unscaled*preds['boxes'].shape[0],items,context

    def dual_loss(self,model,batch):
        x0=batch['img'];b=x0.shape[0]
        with torch.autocast(device_type=x0.device.type,enabled=False):
            gamma=self.sample_gamma(b,x0.device)
            x1=x0.float().pow(gamma)
        raw=model._predict_once(torch.cat((x0,x1),dim=0))
        if not isinstance(raw,dict) or set(raw)!={'boxes','scores','feats'}:
            raise ValueError('Gamma protocol supports the original three-scale Detect raw dictionary only')
        views=[dict(boxes=raw['boxes'][i*b:(i+1)*b],scores=raw['scores'][i*b:(i+1)*b],
                    feats=[f[i*b:(i+1)*b] for f in raw['feats']]) for i in (0,1)]
        batch0=dict(batch,img=x0);batch1=dict(batch,img=x1)
        loss0,items0,c0=self.view_loss(views[0],batch0)
        loss1,items1,c1=self.view_loss(views[1],batch1)
        if not torch.equal(c0['anchors'],c1['anchors']) or not torch.equal(c0['stride'],c1['stride']):
            raise RuntimeError('Views do not share identical scale/grid/stride positions')
        if self.consistency_mode in AUX_MODES:
            # loss0/loss1 are LIVE [box, cls, DFL] vectors, already gained and B-scaled.
            # Do not extract auxiliary classification from the detached logging items.
            auxiliary=(.5*loss1 if self.consistency_mode=='dual_aux_full' else
                torch.stack((loss1.new_zeros(()), .5*loss1[1], loss1.new_zeros(()))))
            total=loss0.sum()+auxiliary.sum()
            items=torch.cat((items0,auxiliary.detach()/b))
            self.last_dual_stats=dict(batch=b,gamma=gamma.detach().cpu(),
                original=loss0.detach(),auxiliary=auxiliary.detach(),total=total.detach())
            if self.debug:self.last_debug=dict(c0=c0,c1=c1,batch0=batch0,batch1=batch1,
                loss0=loss0,loss1=loss1,views=views,auxiliary=auxiliary)
            return total,items
        supervised=.5*(loss0+loss1)
        zero=supervised.sum()*0
        cls_con=box_con=weighted=zero
        mask=(c0['fg'] & c1['fg'] & (c0['gt']==c1['gt'])).detach()
        if self.consistency_mode=='dual_cons':
            cls_con,box_con,mask,q=consistency_terms(c0['logits'],c1['logits'],c0['boxes_pixels'],c1['boxes_pixels'],
                c0['stride'],c0['fg'],c1['fg'],c0['gt'],c1['gt'],c0['quality'],c1['quality'])
            weighted=b*self.consistency_lambda*(self.hyp.cls*(cls_con if self.cls_enabled else zero)
                +self.hyp.box*(box_con if self.box_enabled else zero))
        total=supervised.sum()+weighted
        items=torch.cat((.5*(items0+items1),torch.stack((cls_con.detach(),box_con.detach(),weighted.detach()))))
        self.last_dual_stats=dict(batch=b,gamma=gamma.detach().cpu(),matched=mask.sum().detach(),
            supervised=supervised.sum().detach(),weighted=weighted.detach(),total=total.detach())
        if self.debug:self.last_debug=dict(c0=c0,c1=c1,mask=mask,batch0=batch0,batch1=batch1,loss0=loss0,loss1=loss1)
        return total,items


def checkpoint_rng(model):
    """Called by ALL ranks at epoch boundary; no extra DDP loss/world-size multiplier."""
    criterion=model.criterion
    local=criterion.rng_state()
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        states=[None]*torch.distributed.get_world_size()
        torch.distributed.all_gather_object(states,local)
    else:states=[local]
    return dict(world_size=len(states),ranks=states)


def restore_checkpoint_rng(model,state):
    world=torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
    if state is None or state['world_size']!=world:
        raise ValueError('Missing Gamma RNG state or changed DDP world size; exact RNG resume is unavailable')
    if getattr(model,'criterion',None) is None:model.criterion=model.init_criterion()
    model.criterion.restore_rng(state['ranks'][max(RANK,0)])
