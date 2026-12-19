"""Position ablations use the unchanged original DUO training entry."""
import argparse
from pathlib import Path
import sys

R = Path('/root/autodl-tmp/underwater/yolo-ce')
M = R / 'migration'
sys.path.insert(0, str(R))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--mode', choices=('preflight', 'train'), required=True)
    parser.add_argument('--cuda-smoke', action='store_true')
    options = parser.parse_args()
    config = M / 'duo_all_combo_configs' / ('yolo11n-' + options.model + '.yaml')
    assert config.resolve().is_relative_to(M / 'duo_all_combo_configs') and config.is_file()
    if options.mode == 'preflight':
        import torch
        import ultralytics
        from ultralytics.nn.tasks import DetectionModel
        assert Path(ultralytics.__file__).resolve() == R / 'ultralytics/__init__.py'
        assert torch.__version__ == '2.0.1+cu117'
        torch.set_num_threads(1)
        net = DetectionModel(str(config), nc=4, verbose=False).eval()
        net.to('cuda:0' if options.cuda_smoke else 'cpu')
        with torch.no_grad():
            out = net(torch.zeros(1,3,128,128,device=next(net.parameters()).device))[0]
        assert torch.isfinite(out).all()
        print('POSITION_PREFLIGHT_PASSED', options.model, flush=True)
        return
    report = __import__('json').loads((M / 'duo_all_combo_preflight.json').read_text())
    assert report['status'] == 'passed'
    source = M / 'strict_entries/train_exp97.py'
    text = source.read_text()
    changes = {repr(str(R / 'yolo11n-uddcaconv.yaml')): repr(str(config)),
        repr(str(R / 'runs/strict_original_entries')): repr(str(options.project)),
        "NAME = 'exp97_duo_uddca'": 'NAME = ' + repr(options.model)}
    for old, new in changes.items():
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    exec(compile(text, str(source), 'exec'), dict(__file__=str(source), __name__='__main__'))


if __name__ == '__main__':
    main()
