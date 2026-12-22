import argparse
from runtime import load_model

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source', required=True, help='Image, directory, or video')
    p.add_argument('--device', default='cpu')
    p.add_argument('--conf', type=float, default=.25)
    a=p.parse_args()
    model=load_model()
    for result in model.predict(source=a.source, imgsz=640, conf=a.conf,
                                device=a.device, save=True, stream=True):
        print(result.path, len(result.boxes))
