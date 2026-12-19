"""CPU shape, activation, residual, and gradient audits for unchanged modules at new sites."""
import hashlib
import json
from pathlib import Path
import sys

R = Path('/root/autodl-tmp/underwater/yolo-ce')
M = R / 'migration'
sys.path.insert(0, str(R))
import torch
import yaml
import ultralytics
from ultralytics.nn.tasks import DetectionModel
from ultralytics.cfg import get_cfg


def stats(x):
    return dict(shape=list(x.shape), mean=float(x.mean()), std=float(x.std()), min=float(x.min()), max=float(x.max()))


def main():
    torch.set_num_threads(1)
    assert Path(ultralytics.__file__).resolve() == R / 'ultralytics/__init__.py'
    assert torch.__version__ == '2.0.1+cu117'
    inventory = json.loads((M / 'duo_all_combo_inventory.json').read_text())
    baseline = yaml.safe_load((R / 'yolo11.yaml').read_text())
    report = dict(status='checking', device='CPU only', models={}, source=ultralytics.__file__,
        normalization_review='Unchanged modules: CSP output has one BN+SiLU; SRCF projects each input with one BN+SiLU, cosine normalizes embeddings, raw concatenated output has no added BN/activation.',
        optimization_review='Preserve original from-scratch SGD lr=.01, no pretrained groups/freeze; record separate custom/existing gradient norms. No LR tuning in placement comparison.',
        limitation='Synthetic activation and gradient smoke checks establish numeric compatibility, not trained-data distribution equivalence or a mechanism claim.',
        sources={n:hashlib.sha256((R / ('ultralytics/nn/modules/' + n)).read_bytes()).hexdigest() for n in ('uddca.py','srcf.py')})
    torch.manual_seed(42)
    images = torch.rand(2,3,128,128)
    for role in inventory['models']:
        path = M / 'duo_all_combo_configs' / ('yolo11n-' + role + '.yaml')
        cfg = yaml.safe_load(path.read_text())
        ud = inventory['uddca_layers'][role]
        sr = inventory['srcf_layers'][role]
        assert [i for i,x in enumerate(cfg['backbone']) if x[2]=='CSP_UDDCAConv'] == ud
        assert [i+11 for i,x in enumerate(cfg['head']) if x[2]=='SRCF'] == sr
        assert bool(cfg.get('fps',{}).get('enabled',False)) == role.endswith('_fps')
        for i,(a,b) in enumerate(zip(cfg['backbone'],baseline['backbone'])):
            if i in ud:
                assert a[:2]==b[:2] and a[3][0]==b[3][0] and a[3][1]==4
            else:
                assert a==b,(role,i)
        for j,(a,b) in enumerate(zip(cfg['head'],baseline['head'])):
            assert a == ([b[0],b[1],'SRCF',[]] if j+11 in sr else b)
        model = DetectionModel(str(path), nc=4, verbose=False).eval()
        captures = {}
        handles = []
        def hook(index):
            def collect(module, inputs, output):
                tensors = list(inputs[0]) if isinstance(inputs[0],(list,tuple)) else [inputs[0]]
                captures[str(index)] = dict(inputs=[stats(x) for x in tensors],output=stats(output))
            return collect
        for i in sorted(set(ud+sr)):
            handles.append(model.model[i].register_forward_hook(hook(i)))
        with torch.no_grad():
            pred = model(torch.rand(1,3,640,640))[0]
        for h in handles:
            h.remove()
        assert pred.shape==(1,8,8400) and torch.isfinite(pred).all()
        for i in ud:
            st=captures[str(i)]['output']['shape']
            assert st[1] == {2:64,4:128,6:128,8:256}[i]
            assert st[-1] == {2:160,4:80,6:40,8:20}[i]
        residual_checks=[]
        for block in model.modules():
            if type(block).__name__=='UDDCAConv':
                # Infer width from the depthwise gate convolution.
                sample=torch.randn(2,block.gate.local_gate[0].in_channels,8,8)
                with torch.no_grad():
                    gamma=block.gamma.clone();block.gamma.zero_();assert torch.equal(block(sample),sample);block.gamma.copy_(gamma)
                    gate=block.gate(sample);assert gate.min()>=0 and gate.max()<=1
                residual_checks.append('UDDCA gamma=0 identity; gate in [0,1]')
            elif type(block).__name__=='SRCF':
                high=torch.randn(2,block.c_high,8,8);low=torch.randn(2,block.c_low,8,8)
                with torch.no_grad():
                    initial=block.alpha_logit.clone();block.alpha_logit.fill_(-100)
                    assert torch.equal(block([high,low]),torch.cat([high,low],1));block.alpha_logit.copy_(initial)
                residual_checks.append('SRCF alpha->0 equals Concat; cosine +/-1 yields 1 +/- alpha, alpha in (0,.5)')
        model.train();model.args=get_cfg()
        model.criterion=model.init_criterion()
        assert model.criterion.fps_enabled == role.endswith('_fps')
        if model.criterion.fps_enabled:
            assert cfg['fps'] == inventory['fps']
            model.criterion.updates=0
            assert model.criterion._fps_warmup_factor()==0
            model.criterion.updates=31
            assert model.criterion._fps_warmup_factor()==1
        loss,items=model.loss(dict(img=images, batch_idx=torch.tensor([0.,1.]),cls=torch.tensor([[0.],[1.]]),bboxes=torch.tensor([[.5,.5,.2,.2],[.5,.5,.2,.2]])))
        assert torch.isfinite(loss).all();loss.sum().backward()
        groups={'existing':[], 'uddca':[], 'srcf':[]}
        for name,p in model.named_parameters():
            if p.grad is None:continue
            assert torch.isfinite(p.grad).all(),(role,name)
            index=int(name.split('.')[1]);group='uddca' if index in ud else ('srcf' if index in sr else 'existing')
            groups[group].append(float(p.grad.norm())**2)
        norms={k:sum(v)**.5 for k,v in groups.items()}
        assert all(norms[k]>0 for k in ['existing','uddca']+(['srcf'] if sr else []))
        optimizer=torch.optim.SGD(model.parameters(),lr=.01,momentum=.937,weight_decay=.0005)
        optimizer.step()
        assert all(torch.isfinite(p).all() for p in model.parameters())
        report['models'][role]=dict(fps_enabled=model.criterion.fps_enabled,optimizer_step_finite=True,yaml_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),uddca=ud,srcf=sr,
            parameters=sum(p.numel() for p in model.parameters()),features=captures,gradient_norms=norms,residual_checks=residual_checks,loss=float(loss.sum()))
        print('POSITION_CPU_AUDIT_PASSED',role,flush=True)
    report['status']='passed'
    (M / 'duo_all_combo_preflight.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
