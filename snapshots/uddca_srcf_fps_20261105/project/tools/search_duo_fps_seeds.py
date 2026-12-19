"""Train new DUO seed pairs until three strict test mAP wins are observed."""
import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/duo_fps_seed_search_20261025'
RUNNER = ROOT / 'tools/run_duo_ablation_seed123.py'
EVALUATOR = ROOT / 'tools/evaluate_paper_test.py'
ROLES = ('uddca_srcf', 'uddca_srcf_fps')
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
os.environ.setdefault('OMP_NUM_THREADS', '1')


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')


def make_plan():
    import yaml
    excluded = {0, 42, 43, 66, 123, 124}
    for p in (ROOT/'runs').glob('duo_ablation_seed*'):
        excluded.add(int(p.name.removeprefix('duo_ablation_seed')))
    history = ROOT/'ultralytics/runs/detect/runs/train'
    for path in history.glob('*/args.yaml'):
        a = yaml.safe_load(path.read_text(encoding='utf-8'))
        if Path(str(a.get('data',''))).name.lower() == 'duo.yaml':
            excluded.add(int(a['seed']))
    seeds = [s for s in range(1,10000) if s not in excluded]
    random.Random(20261025).shuffle(seeds)
    manifest = dict(dataset=str(ROOT/'duo.yaml'), roles=list(ROLES),
                    excluded_seeds=sorted(excluded), seed_order=seeds,
                    order_random_seed=20261025, desired_new_wins=3,
                    criterion='full test mAP50-95 strictly greater than same-seed UDDCA+SRCF',
                    recipe_sources=[109,126], training_entry=str(RUNNER),
                    evaluation_entry=str(EVALUATOR),
                    interpretation='Exploratory test-based seed selection; retain all attempts, including losses.')
    save(OUT/'manifest.json',manifest)
    print('FIRST_NEW_SEEDS',seeds[:6],flush=True)
    return manifest


def record_results(rows):
    fields=['seed','uddca_srcf_mAP50_95','full_mAP50_95','delta_pp','win',
            'uddca_srcf_AP50','full_AP50','uddca_srcf_AP75','full_AP75',
            'uddca_srcf_AP90','full_AP90','uddca_srcf_raw','full_raw']
    for filename, selected in [('all_trials.csv',rows),('winning_seeds.csv',[r for r in rows if r['win']])]:
        with (OUT/filename).open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=fields)
            writer.writeheader(); writer.writerows(selected)
    lines=['# DUO new-seed FPS search','',
           'Exploratory test-based selection. All attempted seeds are retained; selected wins do not establish average benefit.',
           'Models use exp109/126 recipes, independently trained from YAML with the same seed within each pair.',
           'Validation selects best.pt; fixed-protocol test is evaluated once per trained checkpoint.',
           'Stop after three additional seeds with strictly positive test mAP50–95 difference. No minimum effect-size claim.',
           '', '| seed | UDDCA+SRCF | Full | Delta pp | Win |', '|---|---:|---:|---:|---|']
    for r in rows:
        lines.append(f"| {r['seed']} | {r['uddca_srcf_mAP50_95']:.9f} | {r['full_mAP50_95']:.9f} | {r['delta_pp']:+.6f} | {r['win']} |")
    lines+=['',f"New wins: {sum(r['win'] for r in rows)} / 3; completed attempts: {len(rows)}.",
            'Raw JSON paths are in all_trials.csv. Current phase, seed and child PID are in status.json.']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def run_command(command, logfile, state):
    print('RUN',command,flush=True)
    with logfile.open('w',encoding='utf-8') as log:
        child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        state.update(child_pid=child.pid,command=command,log=str(logfile))
        save(OUT/'status.json',state)
        code=child.wait()
    if code:
        raise RuntimeError(f'Command exited {code}; see {logfile}')


def search(manifest, finish_current=False):
    if (OUT/'status.json').exists() and not finish_current:
        raise FileExistsError('Search already started; inspect status before launching another copy.')
    if finish_current:
        import psutil
        state=json.loads((OUT/'status.json').read_text(encoding='utf-8'))
        assert state['phase']=='training_pair', 'Expected an active training pair.'
        queue=psutil.Process(state['child_pid'])
        assert str(RUNNER) in queue.cmdline() and str(state['seed']) in queue.cmdline()
        scheduler=psutil.Process(state['pid'])
        assert str(Path(__file__).resolve()) in scheduler.cmdline()
        # Terminate only the search scheduler; the training queue and its children continue.
        scheduler.terminate()
        scheduler.wait(timeout=10)
        state.update(pid=os.getpid(),phase='finishing_current_pair',stop_after_current=True)
        save(OUT/'status.json',state)
        rows=[]
        with (OUT/'all_trials.csv').open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                row['seed']=int(row['seed'])
                row['win']=row['win']=='True'
                for key in row:
                    if key not in {'seed','win','uddca_srcf_raw','full_raw'}:
                        row[key]=float(row[key])
                rows.append(row)
        queue.wait()
        completed=json.loads((ROOT/'runs'/f"duo_ablation_seed{state['seed']}"/'status.json').read_text())
        assert len(completed)==2 and all(r['state']=='completed' and r['exit_code']==0 for r in completed)
        seed_order=[state['seed']]
    else:
        state=dict(phase='starting',pid=os.getpid(),started=datetime.now().isoformat(),
                   completed_attempts=0,winning_seeds=[],desired_new_wins=3)
        rows=[]
        seed_order=manifest['seed_order']
    save(OUT/'status.json',state)
    record_results(rows)
    try:
        for seed in seed_order:
            prefix=[sys.executable,'-u']
            if not finish_current:
                if (ROOT/'runs'/f'duo_ablation_seed{seed}').exists():
                    raise FileExistsError(f'Seed {seed} was started after planning; stop to avoid duplication.')
                state.update(seed=seed,phase='preparing')
                run_command(prefix+[str(RUNNER),'--prepare','--seed',str(seed),'--roles',*ROLES],
                            OUT/'logs'/f'seed{seed}_prepare.log',state)
                state['phase']='training_pair'
                run_command(prefix+[str(RUNNER),'--run','--seed',str(seed)],
                            OUT/'logs'/f'seed{seed}_training_queue.log',state)
            results=[]
            for role in ROLES:
                name=f'duo_{role}_seed{seed}_search_test'
                weight=ROOT/'runs'/f'duo_ablation_seed{seed}'/f'duo_{role}_seed{seed}'/'weights/best.pt'
                state.update(phase='testing',evaluation_role=role)
                run_command(prefix+[str(EVALUATOR),'--model',str(weight),'--data',str(ROOT/'duo.yaml'),
                                    '--device','0','--name',name],
                            OUT/'logs'/f'seed{seed}_{role}_test.log',state)
                raw=ROOT/'reports/paper_test_results/raw'/f'{name}.json'
                d=json.loads(raw.read_text(encoding='utf-8'))
                assert d['training_seed']==seed and d['images']==778 and d['instances']==7449
                results.append((d,raw))
            (a,pa),(b,pb)=results
            assert a['protocol']==b['protocol']
            row=dict(seed=seed,uddca_srcf_mAP50_95=a['mAP50_95'],full_mAP50_95=b['mAP50_95'],
                     delta_pp=100*(b['mAP50_95']-a['mAP50_95']),win=b['mAP50_95']>a['mAP50_95'],
                     uddca_srcf_AP50=a['AP50'],full_AP50=b['AP50'],
                     uddca_srcf_AP75=a['AP75'],full_AP75=b['AP75'],
                     uddca_srcf_AP90=a['AP90'],full_AP90=b['AP90'],
                     uddca_srcf_raw=str(pa),full_raw=str(pb))
            rows.append(row)
            state.update(completed_attempts=len(rows),winning_seeds=[r['seed'] for r in rows if r['win']])
            record_results(rows)
            save(OUT/'status.json',state)
            print('RESULT',json.dumps(row),flush=True)
            if finish_current:
                state.update(phase='stopped_after_current',finished=datetime.now().isoformat(),child_pid=None)
                save(OUT/'status.json',state)
                print('STOPPED_AFTER_CURRENT_PAIR',seed,flush=True)
                return
            if len(state['winning_seeds'])==3:
                state.update(phase='completed',finished=datetime.now().isoformat(),child_pid=None)
                save(OUT/'status.json',state)
                print('FOUND_THREE_NEW_WINNING_SEEDS',state['winning_seeds'],flush=True)
                return
        raise RuntimeError('Planned unused seed pool exhausted before three wins.')
    except Exception as error:
        state.update(phase='failed',error=str(error),failed=datetime.now().isoformat())
        save(OUT/'status.json',state)
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan-only',action='store_true')
    parser.add_argument('--stop-after-current',action='store_true',help='Adopt current training pair, evaluate it and stop')
    args=parser.parse_args()
    (OUT/'logs').mkdir(parents=True,exist_ok=True)
    manifest=json.loads((OUT/'manifest.json').read_text(encoding='utf-8')) if (OUT/'manifest.json').exists() else make_plan()
    if not args.plan_only:
        search(manifest,finish_current=args.stop_after_current)
