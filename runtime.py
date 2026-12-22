"""Register ABC modules for the pinned Ultralytics version, without editing site-packages."""
import inspect
import sys
import ultralytics
from ultralytics.nn import tasks
from modules import scale_route, phase_p2_warm

def register():
    if ultralytics.__version__ != '8.3.9':
        raise RuntimeError('This release requires ultralytics==8.3.9 in a dedicated environment.')
    sys.modules['ultralytics.nn.modules.scale_route'] = scale_route
    sys.modules['ultralytics.nn.modules.phase_p2_warm'] = phase_p2_warm
    tasks.C2fScaleRoute = scale_route.C2fScaleRoute
    tasks.PhaseP2Warm = phase_p2_warm.PhaseP2Warm
    if getattr(tasks, '_abc_registered', False):
        return
    source = inspect.getsource(tasks.parse_model)
    if source.count('C2f,') != 2 or source.count('elif m is Concat:') != 1:
        raise RuntimeError('Unexpected parse_model implementation; use the unmodified pinned package.')
    source = source.replace('C2f,', 'C2f, C2fScaleRoute,')
    source = source.replace('elif m is Concat:', 'elif m in {Concat, PhaseP2Warm}:')
    exec(compile(source, '<abc_parse_model>', 'exec'), tasks.__dict__)
    tasks._abc_registered = True

def load_model(weights=None):
    from pathlib import Path
    import torch
    from ultralytics import YOLO
    register()
    root = Path(__file__).resolve().parent
    path = Path(weights) if weights else root / 'weights/best.pt'
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('format') != 'abc-state-dict-v1':
        raise ValueError('Expected the state-dict checkpoint supplied with this release.')
    model = YOLO(str(root / 'models/yolov8n-abc.yaml'), task='detect')
    model.model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.model.names = checkpoint['names']
    return model
