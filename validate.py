import argparse
from runtime import load_model

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True)
    p.add_argument('--split', choices=['val','test'], default='test')
    p.add_argument('--device', default='cpu')
    a=p.parse_args()
    metrics=load_model().val(data=a.data,split=a.split,imgsz=640,batch=1,
                             device=a.device,conf=.001,iou=.7,max_det=300)
    print(metrics.results_dict)
