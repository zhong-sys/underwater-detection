"""Repeat historical DUO ablations with a selected seed, two GPUs per wave."""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
os.environ.setdefault('OMP_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'runs' / 'duo_ablation_seed123'
SEED = 123
HISTORY = ROOT / 'ultralytics/runs/detect/runs/train'
EXPERIMENTS = [('baseline',92,0),('uddca',97,1),('uddca_srcf',109,0),('uddca_srcf_fps',126,1)]


def prepare():
    import torch
    import yaml
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'configs').mkdir(exist_ok=True)
    (OUT/'logs').mkdir(exist_ok=True)
    sources = [yaml.safe_load((HISTORY/f'baseline_exp_25-{e}'/'args.yaml').read_text(encoding='utf-8'))
               for _,e,_ in EXPERIMENTS]
    excluded = {'model','name','device','save_dir'}
    reference = {k:v for k,v in sources[0].items() if k not in excluded}
    for a in sources[1:]:
        assert {k:v for k,v in a.items() if k not in excluded} == reference
    assert reference['pretrained'] is False and reference['resume'] is False
    plan=[]
    for role,e,gpu in EXPERIMENTS:
        name=f'duo_{role}_seed{SEED}'
        assert not (OUT/name).exists(), f'Refusing to overwrite {OUT/name}'
        weight=HISTORY/f'baseline_exp_25-{e}'/'weights/best.pt'
        checkpoint=torch.load(weight,map_location='cpu')
        old=checkpoint.get('ema') if checkpoint.get('ema') is not None else checkpoint['model']
        cfg=copy.deepcopy(old.yaml)
        cfg.pop('yaml_file',None)
        cfg.pop('channels',None)
        cfg['scale']='n'
        path=OUT/'configs'/f'yolo11n-{role}-seed{SEED}.yaml'
        path.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
        args={k:v for k,v in sources[0].items() if k not in {'save_dir','model'}}
        args.update(model=str(path),seed=SEED,device=str(gpu),project=str(OUT),name=name,exist_ok=False)
        get_cfg(overrides=args)
        model=YOLO(str(path))  # Architecture only. No trained checkpoint weights are loaded.
        model.model.eval()
        with torch.no_grad():
            pred=model.model(torch.zeros(1,3,640,640))
        assert pred[0].shape == (1,8,8400)
        assert model.model.stride.tolist()==[8.,16.,32.]
        criterion=model.model.init_criterion()
        assert criterion.fps_enabled == (role=='uddca_srcf_fps')
        assert not criterion.cdpa_enabled
        record=dict(role=role,source_exp=e,source_args=str(HISTORY/f'baseline_exp_25-{e}'/'args.yaml'),
                    architecture_source_checkpoint=str(weight),initialization='random from YAML; no .load(); no resume',
                    params=sum(p.numel() for p in model.model.parameters()),fps=cfg.get('fps',{}),args=args)
        plan.append(record)
        print('PREPARED',role,'GPU',gpu,'params',record['params'],'FPS',criterion.fps_enabled,flush=True)
        del criterion,model,old,checkpoint
    (OUT/'plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')


def train_one(role, manual=False):
    from ultralytics import YOLO
    plan=json.loads((OUT/'plan.json').read_text(encoding='utf-8'))
    record=next(r for r in plan if r['role']==role)
    marker=OUT/f'.manually_started_{role}'
    if manual:
        marker.write_text('This role was started early on a freed GPU.\n',encoding='utf-8')
    elif marker.exists():
        print('SKIPPED_ALREADY_STARTED_MANUALLY',role,flush=True)
        return
    kwargs=record['args'].copy()
    cfg=kwargs.pop('model')
    assert not (OUT/kwargs['name']).exists()
    print('TRAINING',json.dumps(record,indent=2),flush=True)
    YOLO(cfg).train(**kwargs)


def run_queue():
    plan=json.loads((OUT/'plan.json').read_text(encoding='utf-8'))
    status=[]
    for start in range(0,len(plan),2):
        children=[]
        for record in plan[start:start+2]:
            role=record['role']
            log=(OUT/'logs'/f'{role}.log').open('w',encoding='utf-8')
            command=[sys.executable,'-u',str(Path(__file__).resolve()),'--seed',str(SEED),'--role',role]
            child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            state=dict(role=role,gpu=record['args']['device'],pid=child.pid,state='running',
                       output=str(OUT/record['args']['name']),log=str(OUT/'logs'/f'{role}.log'),command=command)
            status.append(state)
            children.append((child,log,state))
            print('STARTED',json.dumps(state),flush=True)
        (OUT/'status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
        failed=False
        for child,log,state in children:
            code=child.wait()
            log.close()
            state.update(state='completed' if code==0 else 'failed',exit_code=code)
            failed=failed or code!=0
            (OUT/'status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
            print('FINISHED',json.dumps(state),flush=True)
        if failed:
            raise RuntimeError('A training failed; remaining wave was not launched. See logs.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--role',choices=[r for r,_,_ in EXPERIMENTS])
    parser.add_argument('--manual-role',choices=[r for r,_,_ in EXPERIMENTS])
    parser.add_argument('--seed',type=int,default=123)
    parser.add_argument('--device',type=int,choices=[0,1],help='GPU override when preparing selected experiments')
    parser.add_argument('--roles',nargs='+',choices=[r for r,_,_ in EXPERIMENTS])
    a=parser.parse_args()
    SEED=a.seed
    OUT=ROOT/'runs'/f'duo_ablation_seed{SEED}'
    if a.roles:
        EXPERIMENTS=[(role,e,i%2) for i,(role,e,_) in enumerate(
            (record for record in EXPERIMENTS if record[0] in a.roles))]
    if a.device is not None:
        EXPERIMENTS=[(role,e,a.device) for role,e,_ in EXPERIMENTS]
    if a.prepare:
        prepare()
    elif a.role:
        train_one(a.role)
    elif a.manual_role:
        train_one(a.manual_role,manual=True)
    elif a.run:
        run_queue()
    else:
        parser.error('Choose --prepare, --run or --role.')
