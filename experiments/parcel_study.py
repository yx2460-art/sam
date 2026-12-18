"""Three linked parcel experiments using the previously scored regional case."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.ndimage import maximum_filter

from .evaluate_tiles import roi_counts
from .metrics import label_boundary, scores
from .run_tiles import digest, aligned
from .split_instances import sealed, rgb_read
from .tiles import windows, source_ids
from .raster import save_labels


def plan(width, height, bounds, mask, origin, base, mode):
    """One split level. Read full parent tiles, never use GT or error maps."""
    ox, oy = origin
    def active(w):
        x, y = int(w.col_off)-ox, int(w.row_off)-oy
        return mask[max(0,y):y+int(w.height), max(0,x):x+int(w.width)].any()
    size = 256 if mode == 'fixed' else 512
    parents=[w for w in windows(width,height,size,size,bounds) if active(w)]
    split=set()
    if mode=='adaptive':
        complexity=[]
        for i,w in enumerate(parents):
            a=base.read(1,window=w)
            complexity.append((float(label_boundary(a).mean()),i))
        # Bound the refinement budget; equal densities receive the same treatment.
        threshold=np.median([v for v,_ in complexity])
        split={i for v,i in complexity if v>threshold}
    for i,w in enumerate(parents):
        if mode == 'adaptive':
            if i in split:
                x,y = int(w.col_off),int(w.row_off)
                for dy in range(0,int(w.height),256):
                    for dx in range(0,int(w.width),256):
                        child = Window(x+dx,y+dy,min(256,w.width-dx),min(256,w.height-dy))
                        if active(child):
                            yield child
                continue
        yield w


def figures(out, rgb, mask, origin, grids, data, blocks, pair):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'path'})
    ox,oy = origin
    yy,xx = np.where(mask)
    extent = (xx.min(),yy.min(),xx.max()+1,yy.max()+1)
    bg = rgb.copy()
    bg[~mask] = 235
    cyan,red = '#0077bb','#d43d18'
    def show(ax,box,title):
        x,y,r,b = box
        ax.imshow(bg[y:b,x:r],extent=(x,r,b,y),interpolation='none')
        ax.set(xlim=(x,r),ylim=(b,y))
        ax.set_title(title,pad=5)
        ax.axis('off')
    def line(ax,a,color,box):
        x,y,r,b = box
        z=label_boundary(a)&mask
        if z[y:b,x:r].any():
            # Pixel-aligned raster overlay, no contour at artificial crop edges.
            rgba=np.zeros((b-y,r-x,4))
            rgba[maximum_filter(z,3)[y:b,x:r]&mask[y:b,x:r]]=matplotlib.colors.to_rgba(color)
            ax.imshow(rgba,extent=(x,r,b,y),interpolation='none')
    def save(fig,name):
        for ext in ('png','svg'):
            fig.savefig(out/(name+'.'+ext),dpi=350,bbox_inches='tight',pad_inches=.08)
        plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(14,6.5),layout='constrained')
    for col,key in enumerate(('fixed','coarse','adaptive')):
        title={'fixed':'Fixed 256','coarse':'Fixed 512','adaptive':'Adaptive 512 / 256'}[key]
        ax=axes[0,col]
        show(ax,extent,f'{title}  ·  n = {len(grids[key])}')
        for w in grids[key]:
            ax.add_patch(Rectangle((w.col_off-ox,w.row_off-oy),w.width,w.height,
                                   fill=False,ec='#fff4a3',lw=1.2))
        show(axes[1,col],extent,'SAM prediction')
        line(axes[1,col],data[key],cyan,extent)
    save(fig,'01_grids')
    names=['fixed','center','intersection','union','manual','truth']
    titles=['No overlap','Overlap / center','Intersection','Union','Human refinement','Reference']
    fig,axes=plt.subplots(len(blocks),6,figsize=(16,2.8*len(blocks)),squeeze=False,layout='constrained')
    for i,box in enumerate(blocks):
        for ax,key,title in zip(axes[i],names,titles):
            show(ax,box,f'{i+1}  {title}' if ax is axes[i,0] else title)
            line(ax,data[key],cyan,box)
            x,y,r,b=box
            for v in range(x+(-ox-x)%256,r,256):
                ax.axvline(v,color='white',lw=.8,ls='--')
            for v in range(y+(-oy-y)%256,b,256):
                ax.axhline(v,color='white',lw=.8,ls='--')
    save(fig,'02_seams')
    box,A,B=pair
    fig,axes=plt.subplots(2,3,figsize=(11,6),layout='constrained')
    for ax,title,first,second in zip(axes.flat,
            ['Before SAM tiling','Window A','Window B','A and B before fusion','Intersection vs union','Reference'],
            [data['original'],A,None,A,np.minimum(A,B),data['truth']],
            [None,None,B,B,np.maximum(A,B),None]):
        show(ax,box,title)
        def edge(a):
            x,y,r,b=box
            return maximum_filter(label_boundary(a),2)[y:b,x:r]&mask[y:b,x:r]
        x,y,r,b=box
        layer=np.zeros((b-y,r-x,4))
        if first is not None: layer[edge(first)]=matplotlib.colors.to_rgba(cyan)
        if second is not None: layer[edge(second)]=matplotlib.colors.to_rgba(red)
        if first is not None and second is not None:
            layer[edge(first)&edge(second)]=matplotlib.colors.to_rgba('#45236e')
        ax.imshow(layer,extent=(x,r,b,y),interpolation='none')
    fig.legend(handles=[Line2D([],[],color=c,lw=3,label=t) for c,t in
                [(cyan,'A / intersection'),(red,'B / union'),('#45236e','Coincident outlines')]],
                loc='upper center',bbox_to_anchor=(.5,0),ncol=3)
    save(fig,'03_pair')


def choose_pair(run, mask, origin):
    ox,oy=origin
    rows={}
    for line in (run/'windows.jsonl').read_text().splitlines():
        r=json.loads(line)
        rows[r['x'],r['y']]=r
    best=None
    for (x,y),a in rows.items():
        b=rows.get((x,y+192))
        if not b or min(a['width'],a['height'],b['width'],b['height'])<256:
            continue
        # Only two valid observations in this central part of the overlap.
        u,v=x+64-ox,y+192-oy
        if u<0 or v<0 or u+128>mask.shape[1] or v+64>mask.shape[0]:
            continue
        if not mask[v:v+64,u:u+128].all(): continue
        with rasterio.open(run/a['tile']) as f, rasterio.open(run/b['tile']) as g:
            A=f.read(1,window=Window(64,192,128,64))
            B=g.read(1,window=Window(64,0,128,64))
        diff=int(((A>0)!=(B>0)).sum())
        if best is None or diff>best[0]: best=(diff,u,v,A,B,a['index'],b['index'])
    if best is None: raise ValueError('No fully scored pair overlap')
    diff,u,v,A,B,i,j=best
    return (u,v,u+128,v+64),A,B,dict(windows=[i,j],disagreement=diff)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--case',type=Path,default=Path('outputs/region_case2'))
    p.add_argument('--manual',type=Path,default=Path('outputs/region_case2_gap353_addonly_result2'))
    p.add_argument('--scores',type=Path,default=Path('outputs/region_case2_paper_final_eval_v1'))
    a=p.parse_args()
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot
    except ModuleNotFoundError as exc:
        if exc.name != 'matplotlib':
            raise
        p.error('Missing matplotlib. Run: python -m pip install "matplotlib>=3.9,<4"')
    m=sealed(a.case/'experiment.json')
    run=Path(m['source_run'])
    manifest=json.loads((run/'manifest.json').read_text())
    cfg=manifest['parameters']
    old=sealed(a.scores/'scores.json')
    manual=a.manual/'region_result.tif'
    if (old['experiment_sha256']!=digest(a.case/'experiment.json') or
        old['input_sha256'].get(str(manual.resolve()))!=digest(manual) or
        digest(cfg['gt'])!=old['gt_sha256'] or digest(cfg['checkpoint'])!=m['checkpoint_sha256']):
        raise ValueError('Inputs differ from scored experiment')
    if (cfg['tile_size'],cfg['stride'])!=(256,192): raise ValueError('Expected 256/192')
    ox,oy,ex,ey=m['context_xyxy']
    origin=(ox,oy)
    def read(path):
        with rasterio.open(path) as f: return f.read(1)
    mask=read(m['mask'])>0
    data={k:read(v) for k,v in m['candidates'].items()}
    data['manual']=read(manual)
    with rasterio.open(m['image']) as f: rgb=np.moveaxis(f.read(),0,-1)
    with rasterio.open(cfg['gt']) as f: data['truth']=f.read(1,window=Window(ox,oy,ex-ox,ey-oy))
    box,A,B,info=choose_pair(run,mask,origin)
    u,v,r,b=box
    for key,arr in [('union',np.maximum(A,B)),('intersection',np.minimum(A,B))]:
        if not np.array_equal(arr,data[key][v:b,u:r]): raise ValueError('Pair differs from cache')
    # Avoid synthetic borders along the perimeter of a pair crop.
    pair_arrays=[]
    for arr in (A,B):
        canvas=np.pad(arr,((v,ey-oy-b),(u,ex-ox-r)),mode='edge')
        pair_arrays.append(canvas)
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'segment-anything'))
    import torch
    from segment_anything import SamPredictor,sam_model_registry
    from .refine import refine_image
    device=cfg['device']
    model=sam_model_registry[cfg['model_type']](checkpoint=cfg['checkpoint']).to(device).eval()
    predictor=SamPredictor(model)
    options=SimpleNamespace(**manifest['fixed_prompt_parameters'])
    out=a.out
    out.mkdir(parents=True)
    grids={};times={}
    with rasterio.open(cfg['image']) as image,rasterio.open(cfg['prediction']) as base,rasterio.open(cfg['coverage']) as cov:
        for f in (base,cov): aligned(image,f,m['allow_crs_mismatch'])
        @torch.inference_mode()
        def infer(mode):
            start=time.perf_counter()
            grid=list(plan(image.width,image.height,m['region_xyxy'],mask,origin,base,mode))
            result=np.zeros(mask.shape,np.uint32)
            seen=np.zeros(mask.shape,np.uint8)
            calls=0
            for w in grid:
                bands=cfg['rgb_bands']
                tile=rgb_read(image,w,bands,cfg['rgb_range'])
                valid=(cov.read(1,window=w)>0)&(image.read_masks(bands,window=w)>0).all(axis=0)
                tile[~valid]=0
                ids=np.where(valid,base.read(1,window=w),0).astype(np.uint32)
                if ids.any():
                    local,_=refine_image(tile,ids,predictor,options)
                    ids=source_ids(local,ids)
                    calls+=1
                x,y=int(w.col_off)-ox,int(w.row_off)-oy
                l,t=max(0,x),max(0,y)
                r,b=min(mask.shape[1],x+int(w.width)),min(mask.shape[0],y+int(w.height))
                result[t:b,l:r]=ids[t-y:b-y,l-x:r-x]
                seen[t:b,l:r]+=1
            if device.startswith('cuda'): torch.cuda.synchronize(device)
            elapsed=time.perf_counter()-start
            if not (seen[mask]==1).all(): raise ValueError('Incomplete or overlapping plan')
            return grid,result,calls,elapsed
        modes=['fixed','coarse','adaptive']
        for mode in modes: infer(mode)
        for i in range(3):
            for mode in modes[i:]+modes[:i]:
                grids[mode],data[mode],calls,elapsed=infer(mode)
                times.setdefault(mode,dict(tiles=len(grids[mode]),sam_tiles=calls,seconds=[]))['seconds'].append(elapsed)
                print(mode,elapsed,flush=True)
        for key in modes:
            times[key]['median_s']=float(np.median(times[key]['seconds']))
            times[key]['MP_s']=mask.sum()/1e6/times[key]['median_s']
            with rasterio.open(m['image']) as ref:
                save_labels(out/(key+'.tif'),np.where(mask,data[key],0),ref.profile)
    def evaluate(domain):
        return {k:scores(roi_counts(a,data['truth'],domain,m['boundary_tolerance'])) for k,a in data.items() if k!='truth'}
    full=evaluate(mask)
    for key in ('union','intersection','center','original','manual'):
        if any(abs(val-old['evaluation']['interactive' if key=='manual' else key][metric])>1e-8 for metric,val in full[key].items()):
            raise ValueError('Cannot reproduce prior score: '+key)
    yy,xx=np.indices(mask.shape)
    seam=mask&((((xx+ox+16)%256)<32)|(((yy+oy+16)%256)<32))
    candidates=[]
    changed=(data['fixed']>0)!=(data['center']>0)
    for y in range(256-oy%256,mask.shape[0]-127,256):
        for x in range(256-ox%256,mask.shape[1]-127,256):
            if min(x,y)<128: continue
            sl=np.s_[y-128:y+128,x-128:x+128]
            if mask[sl].all(): candidates.append((int((changed&seam)[sl].sum()),x,y))
    blocks=[(x-128,y-128,x+128,y+128) for _,x,y in sorted(candidates,reverse=True)[:3]]
    if not blocks: raise ValueError('No full seam blocks')
    def absolute(box): return [int(z+origin[i%2]) for i,z in enumerate(box)]
    local=[]
    for x,y,r,b in blocks:
        d=np.zeros_like(mask);d[y:b,x:r]=True
        local.append(dict(bounds=absolute((x,y,r,b)),metrics=evaluate(d)))
    report=dict(full=full,seam=evaluate(seam),seam_pixels=int(seam.sum()),blocks=local,
                pair=dict(info,bounds=absolute(box)),timing=times,scoring_pixels=int(mask.sum()),
                grids={k:[list(w.flatten()) for w in g] for k,g in grids.items()})
    (out/'results.json').write_text(json.dumps(report,indent=2))
    with (out/'accuracy.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f)
        fields=['mask_iou','boundary_f1','instance_f1','pq','mask_precision','mask_recall']
        writer.writerow(['domain','method',*fields])
        domains=[('full',full),('seam',report['seam'])]
        domains.extend((f'block_{i+1}',v['metrics']) for i,v in enumerate(local))
        for domain,table in domains:
            for key,row in table.items():
                writer.writerow([domain,key,*[row[field] for field in fields]])
    with (out/'efficiency.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f)
        writer.writerow(['method','tiles','sam_tiles','median_s','MP_s','run1_s','run2_s','run3_s'])
        for k,t in times.items():
            writer.writerow([k,t['tiles'],t['sam_tiles'],t['median_s'],t['MP_s'],*t['seconds']])
    figures(out,rgb,mask,origin,grids,data,blocks,(box,*pair_arrays))


if __name__=='__main__': main()
