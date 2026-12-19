from pathlib import Path
import sys
import importlib.util

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ultralytics"))
for module_name in tuple(sys.modules):
    if module_name == "ultralytics" or module_name.startswith("ultralytics."):
        del sys.modules[module_name]
package_init = ROOT / "ultralytics" / "__init__.py"
package_spec = importlib.util.spec_from_file_location(
    "ultralytics", package_init, submodule_search_locations=[str(ROOT / "ultralytics")]
)
package = importlib.util.module_from_spec(package_spec)
sys.modules["ultralytics"] = package
package_spec.loader.exec_module(package)
from ultralytics import YOLO
import ultralytics


MODEL = ROOT / "yolo11n-uddca-srcf-p5p4-only-fps.yaml"
DATA = ROOT / "duo_small_811.yaml"
PROJECT = ROOT / "ultralytics" / "runs" / "detect" / "runs" / "train"
GRID = (0.0025, 0.005, 0.01, 0.02)


def main():
    print(f"ROOT={ROOT}", flush=True)
    print(f"SYSPATH0={sys.path[:3]}", flush=True)
    print(f"ULTRALYTICS={ultralytics.__file__}", flush=True)
    for lr0 in GRID:
        name = f"fps_lrgrid_duo_small_811_lr{lr0:g}"
        output = PROJECT / name
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite existing run: {output}")

        print(f"START name={name} lr0={lr0}", flush=True)
        model = YOLO(str(MODEL))
        model.train(
            data=str(DATA),
            epochs=300,
            patience=30,
            batch=16,
            imgsz=640,
            device=1,
            workers=8,
            optimizer="SGD",
            lr0=lr0,
            lrf=0.01,
            momentum=0.937,
            weight_decay=0.0005,
            seed=42,
            deterministic=True,
            amp=True,
            pretrained=False,
            scale=0.5,
            mosaic=1.0,
            close_mosaic=10,
            cos_lr=False,
            project=str(PROJECT),
            name=name,
            exist_ok=False,
            cache=False,
        )
        print(f"DONE name={name} lr0={lr0}", flush=True)


if __name__ == "__main__":
    main()
