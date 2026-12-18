"""Tabulate existing figure panels and score the two-window detail without SAM."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from .evaluate_tiles import roi_counts
from .metrics import scores
from .parcel_study import choose_pair
from .run_tiles import digest
from .split_instances import sealed


def pair_scores(case, score_dir, report):
    m = sealed(case / 'experiment.json')
    old = sealed(score_dir / 'scores.json')
    run = Path(m['source_run'])
    cfg = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))['parameters']
    if (old['experiment_sha256'] != digest(case / 'experiment.json')
            or digest(cfg['gt']) != old['gt_sha256']
            or report['scoring_pixels'] != m['scoring_pixels']):
        raise ValueError('Case, GT or evaluation area mismatch')
    for key in ('original', 'intersection', 'union', 'center', 'manual'):
        previous = old['evaluation']['interactive' if key == 'manual' else key]
        if any(abs(previous[k]-v)>1e-8 for k,v in report['full'][key].items()):
            raise ValueError('Prior evaluation differs: '+key)
    ox,oy,_,_ = m['context_xyxy']
    with rasterio.open(m['mask']) as src:
        mask = src.read(1)>0
    box,A,B,info = choose_pair(run,mask,(ox,oy))
    x,y,r,b = box
    bounds = [x+ox,y+oy,r+ox,b+oy]
    if dict(info,bounds=bounds) != report['pair']:
        raise ValueError('Window pair differs from figure 3')
    with rasterio.open(cfg['gt']) as src:
        truth = src.read(1,window=Window(x+ox,y+oy,r-x,b-y))
    arrays = {'A':A,'B':B}
    for key in ('original','intersection','union'):
        with rasterio.open(m['candidates'][key]) as src:
            arrays[key] = src.read(1,window=Window(x,y,r-x,b-y))
    if not (np.array_equal(np.minimum(A,B),arrays['intersection']) and
            np.array_equal(np.maximum(A,B),arrays['union'])):
        raise ValueError('Pair does not reproduce scored fusion')
    rows = {}
    for key,arr in arrays.items():
        counts = roi_counts(arr,truth,np.ones_like(truth,bool),m['boundary_tolerance'])
        rows[key] = dict(scores(counts),foreground=int((arr>0).sum()),
                         gt_foreground=int((truth>0).sum()))
    return rows


def export(study, report, pair):
    fields = ['mask_iou','boundary_f1','instance_f1','pq','mask_precision','mask_recall']
    rows = []
    def add(fig,pos,name,domain,metrics=None,timing=None):
        t = timing or {}
        vals = ['%.4f'%(100*metrics[k]) for k in fields] if metrics else ['—']*len(fields)
        rows.append([fig,pos,name,domain,*vals,t.get('tiles',''),t.get('median_s',''),
                     (metrics or {}).get('foreground',''),(metrics or {}).get('gt_foreground','')])
    for i,key in enumerate(('fixed','coarse','adaptive'),1):
        add(1,f'上排第{i}列',key+' 格网','仅示意',timing=report['timing'][key])
        add(1,f'下排第{i}列',key,'full',report['full'][key],report['timing'][key])
    for i,block in enumerate(report['blocks'],1):
        for j,key in enumerate(('fixed','center','intersection','union','manual'),1):
            add(2,f'第{i}行第{j}列',key,f'block_{i}',block['metrics'][key])
        add(2,f'第{i}行第6列','真值',f'block_{i}')
    for pos,key in [('a','original'),('b','A'),('c','B'),('d 蓝','A'),('d 红','B'),
                    ('e 蓝','intersection'),('e 红','union')]:
        add(3,pos,key,'pair',pair[key])
    add(3,'f','真值','pair')
    header = ['图号','位置','方法','评价域','IoU(%)','边界F1(%)','实例F1(%)','PQ(%)',
              '精确率(%)','召回率(%)','切片数','中位秒数','图3预测前景像素','图3真值前景像素']
    path = study/'figure_metrics.csv'
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        csv.writer(f).writerows([header,*rows])
    for row in [header,*rows]:
        print(*row[:8],sep=' | ')
    print(path.resolve())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,default=Path('outputs/parcel_study_v1'))
    parser.add_argument('--case',type=Path,default=Path('outputs/region_case2'))
    parser.add_argument('--scores',type=Path,default=Path('outputs/region_case2_paper_final_eval_v1'))
    args = parser.parse_args()
    saved = json.loads((args.study/'results.json').read_text(encoding='utf-8'))
    export(args.study,saved,pair_scores(args.case,args.scores,saved))
