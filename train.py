"""Optional single-device training entry; no baseline or ablation variants."""
import argparse
import json
from pathlib import Path
from runtime import register

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True)
    p.add_argument('--device', default='0')
    a=p.parse_args()
    register()
    from ultralytics import YOLO
    from modules.ssa_callbacks import enable_ssa
    root=Path(__file__).resolve().parent
    record=json.loads((root/'records/training_settings.json').read_text())
    model=YOLO(str(root/'models/yolov8n-abc.yaml'), task='detect')
    detach=enable_ssa(model,**record['ssa'])
    settings=record['settings']
    # Historical defaults are recorded, but non-training/export options are not passed.
    keys={'epochs','patience','batch','imgsz','workers','optimizer','lr0','lrf',
          'momentum','weight_decay','warmup_epochs','warmup_momentum','warmup_bias_lr',
          'box','cls','dfl','nbs','hsv_h','hsv_s','hsv_v','degrees','translate','scale',
          'shear','perspective','flipud','fliplr','mosaic','mixup','copy_paste','close_mosaic',
          'seed','deterministic','amp','single_cls','rect','cos_lr','multi_scale'}
    try:
        model.train(data=a.data,device=a.device,pretrained=False,project='runs/abc',
                    name='train',**{k:v for k,v in settings.items() if k in keys})
    finally:
        detach()
