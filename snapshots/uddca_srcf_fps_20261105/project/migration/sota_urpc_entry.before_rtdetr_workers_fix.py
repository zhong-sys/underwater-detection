"""Historical comparator entry; only migration paths, output paths and measured loader settings change."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

R = Path('/root/autodl-tmp/underwater/yolo-ce')
M = R / 'migration'
EXTERNAL = {'ducnet': R / 'baselines/duo_sota/ducnet_official', 'feb_yolo': R / 'baselines/duo_sota/feb_yolo',
            'faster_rcnn': R / 'baselines/sota_mmdetection'}
MODEL_NAME = sys.argv[sys.argv.index('--model') + 1] if '--model' in sys.argv else ''
SOURCE = EXTERNAL.get(MODEL_NAME, R)
sys.path.insert(0, str(SOURCE))
os.environ.pop('MKL_NUM_THREADS', None)
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['YOLO_AUTOINSTALL'] = 'false'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

import torch
import yaml

torch.set_num_threads(1)
torch.set_num_interop_threads(4)


def settings(name, project, workers=None):
    args = yaml.safe_load((M / f'sota_urpc_original_recipes/{name}.yaml').read_text())
    original = args.copy()
    for key in ('task', 'mode', 'model', 'save_dir'):
        args.pop(key, None)
    args.update(data=str(R / 'urpc2021_nonempty_balanced_811.yaml'), device='0', project=str(project), name=name, exist_ok=False, resume=False)
    if workers is not None:
        args['workers'] = workers
    changed = {k: [original.get(k), v] for k, v in args.items() if original.get(k) != v}
    allowed = {'data', 'device', 'project', 'name', 'exist_ok', 'resume', 'workers'}
    assert set(changed) <= allowed, changed
    assert args['seed'] == 42
    print('RECIPE_ADAPTATIONS', json.dumps(changed), flush=True)
    return args


def model_path(name):
    return {'yolov8n': 'yolov8n.yaml', 'yolov10n': 'yolov10n.yaml', 'yolo_ce': str(R / 'yolo11-CE.yaml'),
        'ducnet': str(SOURCE / 'ultralytics/cfg/models/DUCNet.yaml'),
        'feb_yolo': str(SOURCE / 'ultralytics/cfg/models/v8/yolov8n-feb.yaml'),
        'rtdetr_l': str(R / 'runs/sota_baselines/pretrained/rtdetr-l.pt')}[name]


def faster_config(project, workers=0, checkpoint=None):
    from mmengine.config import Config
    text = (M / 'sota_urpc_original_recipes/faster_rcnn_resolved.py').read_text()
    text = text.replace('D:/yolo-ce/datasets/urpc2021_nonempty_balanced_811', str(R.parent / 'datasets/urpc2021_nonempty_balanced_811')).replace('D:/yolo-ce', str(R)).replace('D:/duo/DUO_811', str(R.parent / 'datasets/DUO_811'))
    cfg = Config.fromstring(text, file_format='.py')
    cfg.work_dir = str(project / 'faster_rcnn')
    cfg.load_from = str(checkpoint or R / 'runs/sota_baselines/pretrained/faster_rcnn_r50_fpn_2x_coco_duo_init.pth')
    for key in ('train_dataloader', 'val_dataloader', 'test_dataloader'):
        cfg[key].num_workers = workers
        cfg[key].persistent_workers = workers > 0
    assert cfg.train_cfg.max_epochs == 24 and cfg.train_dataloader.batch_size == 4
    assert cfg.optim_wrapper.type == 'OptimWrapper' and cfg.randomness.seed == 42
    cfg.test_evaluator.classwise = True
    return cfg


def close_loader(loader):
    iterator = getattr(loader, 'iterator', None)
    if iterator is None:
        iterator = getattr(loader, '_iterator', None)
    if iterator is not None and hasattr(iterator, '_shutdown_workers'):
        iterator._shutdown_workers()


def benchmark(name, project):
    """Measure the actual training loader on CPU, without optimizer steps or test data."""
    observations = []
    for workers in (0, 2, 4):
        if name == 'faster_rcnn':
            from mmdet.utils import register_all_modules
            from mmengine.runner import Runner
            register_all_modules()
            loader = Runner.build_dataloader(faster_config(project, workers).train_dataloader, seed=42)
        else:
            from ultralytics import RTDETR
            from ultralytics.models.rtdetr.train import RTDETRTrainer
            args = settings(name, project / f'loader_{workers}', workers)
            args['model'] = model_path(name)
            trainer = RTDETRTrainer(overrides=args)
            trainer.model = RTDETR(model_path(name)).model
            loader = trainer.get_dataloader(trainer.data['train'], batch_size=args['batch'], rank=-1, mode='train')
        iterator = iter(loader)
        for _ in range(3):
            next(iterator)
        begin = time.perf_counter()
        for _ in range(30):
            next(iterator)
        seconds = (time.perf_counter() - begin) / 30
        observations.append({'workers': workers, 'seconds_per_batch': seconds})
        close_loader(loader)
        del iterator, loader
        gc.collect()
    fastest = min(observations, key=lambda x: x['seconds_per_batch'])
    chosen = fastest['workers'] if fastest['seconds_per_batch'] < observations[0]['seconds_per_batch'] * .90 else 0
    result = {'model': name, 'selected_workers': chosen, 'observations': observations,
        'criterion': 'at least 10% faster than workers=0; training loader only; no precision/batch change'}
    (project / f'{name}_loader_benchmark.json').write_text(json.dumps(result, indent=2))
    print('LOADER_BENCHMARK', json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=('yolov8n', 'yolov10n', 'yolo_ce', 'ducnet', 'feb_yolo', 'rtdetr_l', 'faster_rcnn'), required=True)
    parser.add_argument('--mode', choices=('preflight', 'benchmark', 'train', 'test'), required=True)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--workers', type=int)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--cuda-smoke', action='store_true')
    options = parser.parse_args()
    options.project.mkdir(parents=True, exist_ok=True)
    import multiprocessing
    multiprocessing.set_start_method('spawn', force=True)
    if options.model == 'faster_rcnn':
        import mmdet
        import mmcv
        import mmengine
        assert Path(mmdet.__file__).resolve() == SOURCE / 'mmdet/__init__.py'
        assert (mmdet.__version__, mmcv.__version__, mmengine.__version__, torch.__version__) == ('3.3.0', '2.1.0', '0.10.7', '2.0.1+cu117')
        from mmdet.utils import register_all_modules
        register_all_modules()
        if options.mode == 'preflight':
            from mmdet.registry import MODELS
            from mmcv.ops import nms
            cfg = faster_config(options.project)
            model = MODELS.build(cfg.model)
            assert model.roi_head.bbox_head.num_classes == 4
            nms(torch.tensor([[0., 0., 1., 1.]]), torch.ones(1), .5)
            if options.cuda_smoke:
                nms(torch.tensor([[0., 0., 1., 1.]], device='cuda:0'), torch.ones(1, device='cuda:0'), .5)
            print('PREFLIGHT_PASSED', options.model, mmdet.__version__, mmcv.__version__, torch.__version__)
        elif options.mode == 'benchmark':
            benchmark(options.model, options.project)
        else:
            from mmengine.runner import Runner
            cfg = faster_config(options.project, options.workers or 0, options.checkpoint)
            runner = Runner.from_cfg(cfg)
            if options.mode == 'train':
                runner.train()
            else:
                assert options.checkpoint and options.checkpoint.exists()
                metrics = runner.test()
                (options.project / 'faster_rcnn/test_metrics.json').write_text(json.dumps(metrics, indent=2, default=float))
        return
    import ultralytics
    from ultralytics import YOLO, RTDETR
    assert Path(ultralytics.__file__).resolve() == SOURCE / 'ultralytics/__init__.py', ultralytics.__file__
    assert torch.__version__ == '2.0.1+cu117'
    print('IMPORT_SOURCE', ultralytics.__file__, 'TORCH', torch.__version__, flush=True)
    if options.mode == 'preflight':
        from ultralytics.cfg import get_cfg
        get_cfg(overrides=settings(options.model, options.project))
        if options.model == 'rtdetr_l':
            model = RTDETR(model_path(options.model)).model.eval()
        else:
            from ultralytics.nn.tasks import DetectionModel
            from ultralytics.nn.tasks import yaml_model_load
            model = DetectionModel(yaml_model_load(model_path(options.model)), nc=4, verbose=False).eval()
        device = 'cuda:0' if options.cuda_smoke else 'cpu'
        model.to(device)
        with torch.no_grad():
            model(torch.zeros(1, 3, 128, 128, device=device))
        print('PREFLIGHT_PASSED', options.model, sum(p.numel() for p in model.parameters()), flush=True)
    elif options.mode == 'benchmark':
        assert options.model == 'rtdetr_l'
        benchmark(options.model, options.project)
    elif options.mode == 'train':
        args = settings(options.model, options.project, options.workers)
        model = (RTDETR if options.model == 'rtdetr_l' else YOLO)(model_path(options.model))
        if options.model == 'yolo_ce':
            def freeze_sobel(trainer):
                for name, parameter in trainer.model.named_parameters():
                    if '.sobel_branch.' in name:
                        parameter.requires_grad_(False)
            model.add_callback('on_pretrain_routine_end', freeze_sobel)
        model.train(**args)
    else:
        raise ValueError('YOLO-style tests use the original evaluate_paper_test.py entry')


if __name__ == '__main__':
    main()
