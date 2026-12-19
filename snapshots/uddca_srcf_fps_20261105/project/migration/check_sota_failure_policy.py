"""Exercise failure continuation with tiny subprocesses in a temporary directory; no models or GPU."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

SOURCE = Path(__file__).with_name('sota_queue.py')
real_popen = subprocess.Popen
real_sleep = time.sleep
calls = []
stub = '''
from pathlib import Path
import json,sys
root,project,name,kind,eval_name = sys.argv[1:]
if name == 'ducnet':
    print('deliberate startup failure', flush=True)
    raise SystemExit(7)
run=Path(project)/name
if kind == 'train':
    (run/'weights').mkdir(parents=True,exist_ok=True)
    (run/'weights/best.pt').write_bytes(b'simulation only')
    (run/'results.csv').write_text('epoch,metrics/mAP50-95(B)\\n1,0.5\\n')
if kind == 'paper_test':
    raw=Path(root)/'reports/paper_test_results/raw'
    raw.mkdir(parents=True,exist_ok=True)
    (raw/(eval_name+'.json')).write_text(json.dumps({'mAP50_95':0.5}))
'''


def load(root):
    spec = importlib.util.spec_from_file_location('queue_policy_check', SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.R = root
    module.M = root / 'migration'
    module.M.mkdir()
    (root / 'runs').mkdir()
    module.PY = sys.executable
    module.NAMES = ['yolov8n', 'ducnet', 'feb_yolo']
    return module


def fake_popen(command, **kwargs):
    name = command[command.index('--model') + 1]
    if '--mode' in command:
        kind = command[command.index('--mode') + 1]
        project = command[command.index('--project') + 1]
        eval_name = ''
    else:
        checkpoint = Path(name)
        name = checkpoint.parent.parent.name
        project = str(checkpoint.parent.parent.parent)
        kind = 'paper_test'
        eval_name = command[command.index('--name') + 1]
    calls.append((name, kind))
    return real_popen([sys.executable, '-c', stub, str(kwargs['cwd']), project, name, kind, eval_name], **kwargs)


with tempfile.TemporaryDirectory(prefix='sota_policy_check_') as temporary:
    root = Path(temporary)
    q = load(root)
    after = root / 'after.json'
    after.write_text(json.dumps({'status': 'completed'}))
    q.subprocess.Popen = fake_popen
    q.time.sleep = lambda seconds: real_sleep(.02)
    sys.argv = ['check', '--after-status', str(after)]
    assert q.main() == 0
    pointer = json.loads((q.M / 'sota_duo_latest.json').read_text())
    state = json.loads((Path(pointer['directory']) / 'status.json').read_text())
    assert state['status'] == 'completed_with_failures', state
    assert state['completed_tests'] == ['yolov8n', 'feb_yolo'], state
    assert [x['model'] for x in state['failures']] == ['ducnet'], state
    assert ('ducnet', 'train') not in calls and ('feb_yolo', 'paper_test') in calls
    print('FAILURE_CONTINUATION_PASSED', calls)

subprocess.Popen = real_popen
time.sleep = real_sleep
with tempfile.TemporaryDirectory(prefix='sota_stop_check_') as temporary:
    root = Path(temporary)
    q = load(root)
    (q.M / 'sota_duo_STOP').touch()
    after = root / 'after.json'
    after.write_text(json.dumps({'status': 'completed'}))
    sys.argv = ['check', '--after-status', str(after)]
    assert q.main() == 1
    pointer = json.loads((q.M / 'sota_duo_latest.json').read_text())
    state = json.loads((Path(pointer['directory']) / 'status.json').read_text())
    assert state['status'] == 'stopped_by_user'
    print('USER_STOP_PASSED')

with tempfile.TemporaryDirectory(prefix='sota_handoff_check_') as temporary:
    root = Path(temporary)
    q = load(root)
    directory = q.M / 'existing_queue'
    directory.mkdir()
    project = root / 'runs/existing_project'
    project.mkdir()
    previous = dict(status='failed', project=str(project), completed=['yolov8n'],
        completed_tests=['yolov8n'], current=dict(experiment='ducnet', kind='train', log='failure.log'),
        returncode=7, error='deliberate failure')
    (directory / 'status.json').write_text(json.dumps(previous))
    (directory / 'test_summary.json').write_text(json.dumps([dict(model='yolov8n', result={'mAP50_95': .5})]))
    after = root / 'after.json'
    after.write_text(json.dumps({'status': 'completed'}))
    calls.clear()
    q.subprocess.Popen = fake_popen
    q.time.sleep = lambda seconds: real_sleep(.02)
    sys.argv = ['check', '--after-status', str(after), '--resume-directory', str(directory), '--skip-failed']
    assert q.main() == 0
    state = json.loads((directory / 'status.json').read_text())
    assert state['status'] == 'completed_with_failures'
    assert state['completed_tests'] == ['yolov8n', 'feb_yolo']
    assert calls == [('feb_yolo', 'preflight'), ('feb_yolo', 'train'), ('feb_yolo', 'paper_test')], calls
    print('LEGACY_HANDOFF_PASSED')
subprocess.Popen = real_popen
time.sleep = real_sleep
