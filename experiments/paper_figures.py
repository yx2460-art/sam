"""Export reproducible six-panel SVG figures with embedded raster panels."""
import argparse
import base64
import html
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from .report_regions import overlay, save_png
from .run_tiles import aligned, digest
from .split_instances import sealed, rgb_read


def sheet(output, name, panels, bounds, zoom=None):
    x0,y0,x1,y1=bounds
    width,height=x1-x0,y1-y0
    gap,title=36,42
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{2*width+gap}" height="{3*(height+title)+2*gap}" viewBox="0 0 {2*width+gap} {3*(height+title)+2*gap}">', '<rect width="100%" height="100%" fill="white"/>']
    for i,(label,path) in enumerate(panels):
        x=(i%2)*(width+gap);y=(i//2)*(height+title+gap)
        encoded=base64.b64encode(path.read_bytes()).decode()
        font=min(24,int(width/(len(label)+4)*1.65))
        parts.append(f'<text x="{x}" y="{y+29}" font-family="sans-serif" font-size="{font}">({chr(97+i)}) {html.escape(label)}</text>')
        parts.append(f'<image x="{x}" y="{y+title}" width="{width}" height="{height}" href="data:image/png;base64,{encoded}"/>')
        if zoom:
            a,b,c,d=zoom
            parts.append(f'<rect x="{x+a-x0}" y="{y+title+b-y0}" width="{c-a}" height="{d-b}" fill="none" stroke="#ff7800" stroke-width="3"/>')
    parts.append('</svg>')
    (output/f'{name}.svg').write_text('\n'.join(parts),encoding='utf-8')
    # External PNG references avoid libxml text-node limits in desktop viewers.
    external='\n'.join(parts)
    for _,path in panels:
        encoded=base64.b64encode(path.read_bytes()).decode()
        external=external.replace('data:image/png;base64,'+encoded,path.name)
    (output/f'{name}_linked.svg').write_text(external,encoding='utf-8')


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--experiment-dir',type=Path,required=True)
    p.add_argument('--result-dir',type=Path,required=True)
    p.add_argument('--score-dir',type=Path,required=True)
    p.add_argument('--gt',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--zoom',type=int,nargs=4,default=[1536,7232,1792,7488],metavar=('X0','Y0','X1','Y1'))
    a=p.parse_args();m=sealed(a.experiment_dir/'experiment.json')
    r=sealed(a.result_dir/'region_result.json');s=sealed(a.score_dir/'scores.json')
    if r['experiment_sha256']!=digest(a.experiment_dir/'experiment.json') or s['experiment_sha256']!=r['experiment_sha256']:
        raise ValueError('Experiment/result/score mismatch')
    for path,value in s['input_sha256'].items():
        if digest(path)!=value: raise ValueError(f'Changed scored input: {path}')
    if digest(a.gt)!=s['gt_sha256']: raise ValueError('Changed GT')
    bounds=m['region_xyxy'];cx,cy,_,_=m['context_xyxy']
    x0,y0,x1,y1=bounds;zx,zy,ze,zf=a.zoom
    if not (x0<=zx<ze<=x1 and y0<=zy<zf<=y1): raise ValueError('Zoom outside region')
    if a.output_dir.exists(): raise FileExistsError('Use a new output directory')
    with rasterio.open(m['image']) as src:
        rgb=rgb_read(src,Window(0,0,src.width,src.height),[1,2,3],None)
        with rasterio.open(m['mask']) as mask: aligned(src,mask,False);domain=mask.read(1)>0
        arrays={}
        for key,path in [('Original prediction',m['candidates']['original']),('Intersection',m['candidates']['intersection']),('Union',m['candidates']['union']),('Human refinement',str(a.result_dir/'region_result.tif'))]:
            with rasterio.open(path) as data: aligned(src,data,False);arrays[key]=data.read(1)
        with rasterio.open(a.gt) as gt:
            arrays['Ground truth']=gt.read(1,window=Window(cx,cy,src.width,src.height))
    a.output_dir.mkdir(parents=True)
    full=[];detail=[]
    for i,(label,data) in enumerate([('Image',None),*arrays.items()]):
        image=rgb.copy() if data is None else overlay(rgb,data,domain)
        if data is None: image[~domain]=(image[~domain]*0.2).astype(np.uint8)
        f=a.output_dir/f'panel_{i}.png';z=a.output_dir/f'zoom_{i}.png'
        save_png(f,image[y0-cy:y1-cy,x0-cx:x1-cx])
        save_png(z,image[zy-cy:zf-cy,zx-cx:ze-cx])
        full.append((label,f));detail.append((label,z))
    sheet(a.output_dir,'comparison',full,bounds,a.zoom)
    sheet(a.output_dir,'detail_region36',detail,a.zoom)
    (a.output_dir/'figure_metadata.json').write_text(json.dumps(dict(region=bounds,zoom=a.zoom,scoring_pixels=s['scoring_pixels'],scores=s['evaluation'],note='Dark pixels excluded from scoring; same cyan rendering for all labels. Zoom fixed from prior visual selection, not GT ranking.'),indent=2),encoding='utf-8')
    print(a.output_dir.resolve())


if __name__=='__main__': main()
