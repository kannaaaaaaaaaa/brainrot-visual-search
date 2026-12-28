from pathlib import Path
import argparse
from collections import deque
import json
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection

parser=argparse.ArgumentParser()
parser.add_argument('--image-dir',type=Path,default=Path('upload'))
parser.add_argument('--data-dir',type=Path,default=Path('brainrot_analysis/data'))
parser.add_argument('--output-dir',type=Path,default=Path('maze_overlay_analysis'))
a=parser.parse_args()
out=a.output_dir
for name in ('data','figures','participant_scanpaths'): (out/name).mkdir(exist_ok=True,parents=True)
f=pd.read_csv(a.data_dir/'maze_fixations.csv')
t=pd.read_csv(a.data_dir/'trial_metrics.csv')
assert len(t)==42 and t[['participant_id','maze_position']].drop_duplicates().shape[0]==42
assert t.accuracy.isna().all()
f=f[f.valid_fixation].copy()
assert len(f)==1025
# 11 x 11 maze cells. Grid centers are read from the actual supplied artwork.
X=np.linspace(503,1416,12); Y=np.linspace(83,996,12)
XC=(X[:-1]+X[1:])/2; YC=(Y[:-1]+Y[1:])/2
START=(5,5)
LABELS={
 'maze_s1_01':{'left':'A','right':'B','top':'C'},
 'maze_s2_01':{'top':'B','right':'C','bottom':'A'},
 'maze_s3_01':{'top':'B','left':'C','right':'A'},
 'maze_s1_02':{'left':'A','right':'B','bottom':'C'},
 'maze_s2_02':{'right':'A','top':'C','left':'B'},
 'maze_s3_02':{'top':'B','right':'C','bottom':'A'},
}
names=list(LABELS)
maze={}
def cellxy(cell): r,c=cell; return (XC[c],YC[r])
def border_xy(side,j):
    return {'top':(XC[j],Y[0]),'bottom':(XC[j],Y[-1]),'left':(X[0],YC[j]),'right':(X[-1],YC[j])}[side]
def solve(stem):
    img=np.asarray(Image.open(a.image_dir/(stem+'.webp')).convert('RGB'))
    assert img.shape==(1080,1920,3)
    gray=img.mean(2)
    def gap(x,y):
        ix,iy=round(x),round(y)
        return np.median(gray[iy-3:iy+4,ix-3:ix+4])>50
    edges={}
    for r in range(11):
        for c in range(11):
            edges[r,c]=[]
            for dr,dc in [(1,0),(-1,0),(0,1),(0,-1)]:
                rr,cc=r+dr,c+dc
                if 0<=rr<11 and 0<=cc<11 and gap((XC[c]+XC[cc])/2,(YC[r]+YC[rr])/2):
                    edges[r,c].append((rr,cc))
    pred={START:None}; q=deque([START])
    while q:
        u=q.popleft()
        for v in edges[u]:
            if v not in pred: pred[v]=u;q.append(v)
    exits={}
    for j in range(11):
        for side,cell in [('top',(0,j)),('bottom',(10,j)),('left',(j,0)),('right',(j,10))]:
            bx,by=border_xy(side,j)
            if gap(bx,by):
                label=LABELS[stem][side]; assert label not in exits
                exits[label]={'label':label,'side':side,'border':(bx,by),'cell':cell,'reachable':cell in pred}
    assert set(exits)==set('ABC')
    good=[label for label,e in exits.items() if e['reachable']]
    assert len(good)==1
    correct=good[0]; e=exits[correct]; path=[]; cur=e['cell']
    while cur is not None: path.append(cur);cur=pred[cur]
    path=path[::-1]
    assert path[0]==START and all(v in edges[u] for u,v in zip(path,path[1:]))
    # Original maze walls must not be crossed by the solution's centerline.
    for u,v in zip(path,path[1:]):
        x1,y1=cellxy(u);x2,y2=cellxy(v)
        assert all(gap(x,y) for x,y in zip(np.linspace(x1,x2,12),np.linspace(y1,y2,12)) if not ((x-960)**2+(y-540)**2<24**2))
    return {'image':img,'correct':correct,'path':path,'exits':exits,'reachable':set(pred),'stem':stem}
for stem in names: maze[stem]=solve(stem)
# Detect each fixation's maze-cell location and exit-area visit.
# Exit AOI extends 80 px on either side of border, 55 px tangentially
# (contains gap, adjacent corridor cell, and outside letter).
def classify(x,y,m):
    if X[0]<=x<X[-1] and Y[0]<=y<Y[-1]:
        cell=(int(np.searchsorted(Y,y,side='right')-1),int(np.searchsorted(X,x,side='right')-1))
        region='start' if cell==START else 'solution_path' if cell in m['path'] else 'reachable_detour' if cell in m['reachable'] else 'unreachable_region'
    else:
        cell=None;region='outside_maze'
    exit_label=''
    for label,e in m['exits'].items():
        bx,by=e['border']
        if e['side'] in ('top','bottom'):
            hit=abs(x-bx)<=55 and abs(y-by)<=80
        else: hit=abs(y-by)<=55 and abs(x-bx)<=80
        if hit: exit_label=label
    return cell,region,exit_label
answer=[]
for pos,stem in enumerate(names,1):
    m=maze[stem]
    answer.append({'maze_position':pos,'stage':'Pre' if pos<=3 else 'Post','maze_image':stem+'.webp','correct_exit':m['correct'],'route_cells_including_start':len(m['path']),'route_steps':len(m['path'])-1,'reachable_maze_cells':len(m['reachable']),'correct_exit_x':m['exits'][m['correct']]['border'][0],'correct_exit_y':m['exits'][m['correct']]['border'][1]})
pd.DataFrame(answer).to_csv(out/'data'/'maze_answer_key.csv',index=False)
# Save route and exits in pixel coordinate JSON for reproducibility.
with open(out/'data'/'solution_routes.json','w') as g:
    json.dump({s:{'correct_exit':m['correct'],'route_grid_cells':m['path'],'route_pixels':[cellxy(c) for c in m['path']]+[m['exits'][m['correct']]['border']],'exits':m['exits']} for s,m in maze.items()},g,indent=2)
records=[]; classified=[]
for row in t.itertuples(index=False):
    stem=Path(row.maze_image).stem; m=maze[stem]
    ff=f[(f.participant_id==row.participant_id)&(f.maze_position==row.maze_position)].sort_values('maze_time_ms').copy()
    categories=[classify(x,y,m) for x,y in zip(ff.CURRENT_FIX_X,ff.CURRENT_FIX_Y)]
    ff['cell_row']=[c[0][0] if c[0] else np.nan for c in categories]
    ff['cell_col']=[c[0][1] if c[0] else np.nan for c in categories]
    ff['region']=[c[1] for c in categories];ff['exit_aoi']=[c[2] for c in categories]
    ff['correct_exit']=m['correct'];ff['gaze_quality_pass']=row.gaze_quality_pass
    classified.append(ff)
    dur=ff.CURRENT_FIX_DURATION
    nonstart=ff.region.isin(['solution_path','reachable_detour','unreachable_region'])
    den=dur[nonstart].sum()
    path=ff.region=='solution_path'
    route_cells=set(zip(ff.loc[path,'cell_row'],ff.loc[path,'cell_col']))
    exitvis=ff[ff.exit_aoi!='']
    late=exitvis[(exitvis.maze_time_ms+exitvis.CURRENT_FIX_DURATION)>=max(0,row.timing_proxy_s*1000-1000)]
    last=exitvis.exit_aoi.iloc[-1] if len(exitvis) else ''
    lastlate=late.exit_aoi.iloc[-1] if len(late) else ''
    dct={'participant_id':row.participant_id,'video_type':row.video_type,'stage':row.stage,'maze_position':row.maze_position,'maze_image':row.maze_image,'correct_exit':m['correct'],
         'gaze_quality_pass':row.gaze_quality_pass,'valid_gaze_pct':row.valid_gaze_pct,'maze_display_time_s':row.timing_proxy_s,'included_fixations':len(ff),
         'fixation_dwell_ms':dur.sum(),'nonstart_in_maze_dwell_ms':den,'solution_path_dwell_pct':100*dur[path].sum()/den if den else np.nan,
         'reachable_detour_dwell_pct':100*dur[ff.region=='reachable_detour'].sum()/den if den else np.nan,
         'unreachable_region_dwell_pct':100*dur[ff.region=='unreachable_region'].sum()/den if den else np.nan,
         'route_cell_coverage_pct':100*len(route_cells)/(len(m['path'])-1),
         'start_dwell_pct_of_all':100*dur[ff.region=='start'].sum()/dur.sum() if dur.sum() else np.nan,
         'outside_dwell_pct_of_all':100*dur[ff.region=='outside_maze'].sum()/dur.sum() if dur.sum() else np.nan,
         'correct_exit_seen':bool((ff.exit_aoi==m['correct']).any()),
         'incorrect_exit_seen':bool(((ff.exit_aoi!='')&(ff.exit_aoi!=m['correct'])).any()),
         'last_exit_aoi':last,'last_exit_aoi_final_1s':lastlate,
         'late_exit_matches_solution':bool(lastlate==m['correct']) if lastlate else None,
         'recorded_response':'','behavioral_accuracy':np.nan}
    for lab in 'ABC':
        dct[f'exit_{lab}_dwell_ms']=dur[ff.exit_aoi==lab].sum()
    records.append(dct)
tr=pd.DataFrame(records); fc=pd.concat(classified,ignore_index=True)
assert len(tr)==42 and len(fc)==1025
assert np.allclose(tr[['solution_path_dwell_pct','reachable_detour_dwell_pct','unreachable_region_dwell_pct']].sum(axis=1),100)
tr.to_csv(out/'data'/'maze_gaze_metrics.csv',index=False)
fc.to_csv(out/'data'/'classified_fixations.csv',index=False)
valid=tr[tr.gaze_quality_pass]
summary=[]
for (pos,vid),g in valid.groupby(['maze_position','video_type']):
    correct_late=g.late_exit_matches_solution.eq(True).sum()
    late_known=g.late_exit_matches_solution.notna().sum()
    summary.append({'maze_position':pos,'stage':g.stage.iloc[0],'maze_image':g.maze_image.iloc[0],'video_type':vid,'correct_exit':g.correct_exit.iloc[0],'n_usable':len(g),'mean_solution_path_dwell_pct':g.solution_path_dwell_pct.mean(),'mean_route_cell_coverage_pct':g.route_cell_coverage_pct.mean(),'mean_reachable_detour_dwell_pct':g.reachable_detour_dwell_pct.mean(),'mean_unreachable_region_dwell_pct':g.unreachable_region_dwell_pct.mean(),'n_correct_exit_seen':g.correct_exit_seen.sum(),'n_wrong_exit_seen':g.incorrect_exit_seen.sum(),'n_late_exit_aoi_observed':late_known,'n_late_exit_aoi_matches_solution':correct_late,'n_late_exit_aoi_no_observation':len(g)-late_known})
summ=pd.DataFrame(summary)
summ.to_csv(out/'data'/'maze_group_summary.csv',index=False)
# Paired participant stage summaries, with same minimum 2 usable mazes per block.
metrics=['solution_path_dwell_pct','route_cell_coverage_pct','reachable_detour_dwell_pct','unreachable_region_dwell_pct','correct_exit_seen','incorrect_exit_seen']
ps=valid.groupby(['participant_id','video_type','stage'])[metrics].mean()
ct=valid.groupby(['participant_id','video_type','stage']).size()
ps=ps[ct>=2].reset_index()
paired=[]
for metric in metrics:
    w=ps.pivot(index=['participant_id','video_type'],columns='stage',values=metric).dropna()
    for vid in ['Brainrot','Neutral']:
        q=w[w.index.get_level_values('video_type')==vid]
        c=q.Post-q.Pre
        paired.append({'metric':metric,'video_type':vid,'n_paired':len(q),'pre_mean':q.Pre.mean(),'post_mean':q.Post.mean(),'mean_change':c.mean()})
paired=pd.DataFrame(paired);paired.to_csv(out/'data'/'paired_stage_route_summary.csv',index=False)

# Figures: true screen pixel coordinate extent, crop consistently around maze and exit labels for legibility.
# 10px bins, smoothing sigma 35px. Normalize each participant's total valid fixation dwell before averaging.
colors={'Brainrot':'#CC503A','Neutral':'#197C93'}
dens={}
for pos,stem in enumerate(names,1):
    for vid in colors:
        gg=fc[(fc.maze_position==pos)&(fc.video_type==vid)&fc.gaze_quality_pass]
        hist=[]
        for pid,d in gg.groupby('participant_id'):
            h,_,_=np.histogram2d(d.CURRENT_FIX_Y,d.CURRENT_FIX_X,bins=(108,192),range=((0,1080),(0,1920)),weights=d.CURRENT_FIX_DURATION)
            # normalize before smoothing and rescale to preserve probability mass near edges
            h=gaussian_filter(h/h.sum(),3.5,mode='constant'); hist.append(h/h.sum()*100)
        assert hist
        dens[pos,vid]=np.mean(hist,axis=0)
VMAX=max(x.max() for x in dens.values())
cm=LinearSegmentedColormap.from_list('heat',['#ffdf57','#ff9829','#e74725','#950e31'])
route_color='#00E5FF'
timecm=plt.get_cmap('plasma')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})
CROP=(410,1510,1080,0)
def background(ax,m):
    # Neutral gray maze, no  rescaling.
    ax.imshow(m['image'],extent=(0,1920,1080,0),interpolation='nearest')
    ax.set(xlim=CROP[:2],ylim=CROP[2:],aspect='equal',xticks=[],yticks=[])
    for s in ax.spines.values(): s.set_visible(False)
def draw_route(ax,m,alpha=1):
    xy=[cellxy(c) for c in m['path']]+[m['exits'][m['correct']]['border']]
    line,=ax.plot(*np.array(xy).T,color=route_color,lw=2.8,ls=(0,(6,3)),alpha=alpha,zorder=5,solid_capstyle='round')
    line.set_path_effects([pe.Stroke(linewidth=4.2,foreground='#073A49',alpha=.8),pe.Normal()])
    ax.scatter([xy[-1][0]],[xy[-1][1]],s=120,facecolor='none',edgecolor=route_color,linewidth=2.2,zorder=6)
def heat(ax,m,dd):
    background(ax,m)
    rgba=cm(np.clip(dd/VMAX,0,1))
    rgba[:,:,3]=np.clip((dd/VMAX)**.58*.91,0,.91)
    rgba[:,:,3][dd<VMAX*.012]=0
    ax.imshow(rgba,extent=(0,1920,1080,0),interpolation='bilinear',zorder=2)
    # Re-draw black walls and lettering above heat layer so maze remains clear.
    dark=m['image'].mean(axis=2)<42
    ink=np.zeros((*dark.shape,4),dtype=np.float32);ink[:,:,3]=dark*.94
    ax.imshow(ink,extent=(0,1920,1080,0),interpolation='nearest',zorder=3)
    draw_route(ax,m,alpha=.9)
def scan(ax,m,d,detail=True):
    background(ax,m); draw_route(ax,m,.72)
    d=d.sort_values('maze_time_ms')
    xy=d[['CURRENT_FIX_X','CURRENT_FIX_Y']].to_numpy()
    if not len(d): return
    end=max((d.maze_time_ms+d.CURRENT_FIX_DURATION).max(),1)
    frac=d.maze_time_ms.to_numpy()/end
    if len(d)>1:
        lines=LineCollection(np.stack([xy[:-1],xy[1:]],axis=1),colors=timecm(frac[1:]),linewidths=1.5 if detail else 1.0,alpha=.85,zorder=7)
        ax.add_collection(lines)
    size=np.clip(d.CURRENT_FIX_DURATION.to_numpy()*.24,16,190) if detail else np.clip(d.CURRENT_FIX_DURATION.to_numpy()*.11,7,95)
    ax.scatter(xy[:,0],xy[:,1],s=size,c=frac,cmap=timecm,vmin=0,vmax=1,edgecolor='white',linewidth=.65,zorder=8,alpha=.9)
    if detail:
        for i,(x,y) in enumerate(xy):
            if i==0 or i==len(xy)-1 or (i+1)%5==0:
                txt=ax.annotate(str(i+1),(x,y),xytext=(4,4),textcoords='offset points',fontsize=8,weight='bold',color='white',zorder=9)
                txt.set_path_effects([pe.withStroke(linewidth=2,foreground='#27212C')])
def solution(ax,m):
    background(ax,m);draw_route(ax,m)
def save(fig,path,dpi=170):
    fig.savefig(path,dpi=dpi,bbox_inches='tight',pad_inches=.20,facecolor='white')
    plt.close(fig)
# Solution key
fig,axs=plt.subplots(2,3,figsize=(13,8.8))
for i,(ax,stem) in enumerate(zip(axs.flat,names),1):
    m=maze[stem];solution(ax,m);ax.set_title(f'Maze {i}  |  {"Pre" if i<=3 else "Post"}  |  Exit {m["correct"]}',loc='left',fontweight='bold',fontsize=13)
fig.suptitle('Maze answer key',fontsize=22,fontweight='bold',x=.03,ha='left')
fig.text(.03,.015,'Cyan dashed line = shortest traversable route from S to the only reachable exit. Routes solved from wall geometry; answers reported by participants are not available.',fontsize=10,color='#334155')
fig.tight_layout(rect=(0,.05,1,.93));save(fig,out/'figures'/'00_maze_answer_key.png')
# All six equal-scale comparisons, each complete on one page.
for pos,stem in enumerate(names,1):
    m=maze[stem];fig,axs=plt.subplots(2,2,figsize=(11.8,11.5))
    selected={}
    for i,vid in enumerate(colors):
        rr=summ[(summ.maze_position==pos)&(summ.video_type==vid)].iloc[0]
        q=valid[(valid.maze_position==pos)&(valid.video_type==vid)]
        ax=axs[0,i];heat(ax,m,dens[pos,vid])
        ax.set_title(f'{vid if vid=="Brainrot" else "Neutral / ASMR"}  |  n={len(q)}\nPath dwell {rr.mean_solution_path_dwell_pct:.0f}%  •  Correct exit seen {rr.n_correct_exit_seen}/{rr.n_usable}',loc='left',fontsize=12,fontweight='bold',color=colors[vid],pad=8)
        # Choose representative nearest median display duration; ties resolved by participant id.
        med=q.maze_display_time_s.median();chosen=q.assign(delta=(q.maze_display_time_s-med).abs()).sort_values(['delta','participant_id']).iloc[0]
        selected[vid]=chosen.participant_id
        d=fc[(fc.maze_position==pos)&(fc.participant_id==chosen.participant_id)]
        ax=axs[1,i];scan(ax,m,d)
        ax.set_title(f'Example scanpath  |  {chosen.participant_id}  |  {chosen.maze_display_time_s:.1f}s\n{chosen.included_fixations} fixations  •  Path dwell {chosen.solution_path_dwell_pct:.0f}%',loc='left',fontsize=12,fontweight='bold',color=colors[vid],pad=8)
    header=f'Maze {pos}  |  {"Before video" if pos<=3 else "After video"}  |  Correct exit: {m["correct"]}'
    fig.suptitle(header,fontsize=21,fontweight='bold',x=.035,ha='left',y=.99)
    fig.text(.035,.951,'Top: fixation-duration heatmaps     Bottom: representative time-ordered fixation sequences',fontsize=11,color='#334155')
    # fixed bars for heat scale and scanpath progression.
    fig.subplots_adjust(top=.89,bottom=.118,hspace=.19,wspace=.04,left=.035,right=.965)
    cax=fig.add_axes([.11,.072,.32,.012]); cb=fig.colorbar(ScalarMappable(norm=Normalize(0,VMAX),cmap=cm),cax=cax,orientation='horizontal')
    cb.set_label('Smoothed fixation dwell per 10×10 px bin (%)',fontsize=9); cb.ax.tick_params(labelsize=8)
    cax2=fig.add_axes([.60,.072,.30,.012]);cb2=fig.colorbar(ScalarMappable(norm=Normalize(0,1),cmap=timecm),cax=cax2,orientation='horizontal',ticks=[0,1])
    cb2.ax.set_xticklabels(['Early','Late']);cb2.set_label('Fixation sequence (circle size = duration)',fontsize=9);cb2.ax.tick_params(labelsize=8)
    fig.text(.035,.017,'Cyan dashed: solved route. Path dwell excludes start and off-maze fixations. Exit viewed ≠ answer selected. Example nearest median time.',fontsize=9,color='#334155')
    save(fig,out/'figures'/f'maze_{pos:02d}_heatmaps_scanpaths.png')
    # Participant-level grid, all 7 including flagged trials, compact grouping.
    fig,axs=plt.subplots(2,4,figsize=(16,8.5))
    for i,vid in enumerate(colors):
        group=tr[(tr.maze_position==pos)&(tr.video_type==vid)].sort_values('participant_id')
        for j,rec in enumerate(group.itertuples()):
            ax=axs[i,j]
            d=fc[(fc.maze_position==pos)&(fc.participant_id==rec.participant_id)]
            scan(ax,m,d,detail=False)
            flag='' if rec.gaze_quality_pass else '  [LOW QUALITY]'
            ax.set_title(f'{rec.participant_id}  |  {vid}{flag}\n{rec.included_fixations} fixations  |  {rec.valid_gaze_pct:.0f}% valid gaze\nPath dwell {rec.solution_path_dwell_pct:.0f}%  |  Last late exit {rec.last_exit_aoi_final_1s or "—"}',loc='left',fontsize=9,fontweight='bold',color=colors[vid],pad=6)
        for j in range(len(group),4):axs[i,j].set_visible(False)
    fig.suptitle(f'Maze {pos}: individual scanpaths  |  Correct exit {m["correct"]}',x=.03,ha='left',fontsize=21,fontweight='bold')
    fig.text(.03,.02,'Dashed cyan: solution. Purple to yellow: early to late. Circles: fixation durations. Low-quality trials shown for audit but excluded from group summaries.',fontsize=10,color='#334155')
    fig.tight_layout(rect=(0,.06,1,.92));save(fig,out/'participant_scanpaths'/f'maze_{pos:02d}_all_participants.png',dpi=165)
# Heatmap atlas: 3 rows x2 conditions per stage (two exports)
for stage,positions in [('pre',[1,2,3]),('post',[4,5,6])]:
    fig,axs=plt.subplots(3,2,figsize=(10,13.5))
    for j,pos in enumerate(positions):
        stem=names[pos-1];m=maze[stem]
        for k,vid in enumerate(colors):
            rr=summ[(summ.maze_position==pos)&(summ.video_type==vid)].iloc[0]
            ax=axs[j,k];heat(ax,m,dens[pos,vid])
            ax.set_title(f'Maze {pos} • {vid} (n={rr.n_usable}) • Exit {m["correct"]}\nPath dwell {rr.mean_solution_path_dwell_pct:.0f}%  |  Exit seen {rr.n_correct_exit_seen}/{rr.n_usable}',fontsize=11,loc='left',fontweight='bold',color=colors[vid],pad=6)
    fig.suptitle(f'{"Before" if stage=="pre" else "After"} video: fixation heatmaps',fontsize=22,fontweight='bold',x=.03,ha='left')
    fig.subplots_adjust(top=.91,bottom=.09,wspace=.03,hspace=.22)
    cb=fig.colorbar(ScalarMappable(norm=Normalize(0,VMAX),cmap=cm),cax=fig.add_axes([.20,.055,.60,.012]),orientation='horizontal')
    cb.set_label('Smoothed fixation dwell per 10×10 px bin (%)')
    fig.text(.03,.012,'Same scale across every maze and group; cyan route is the verified solution. Each participant contributes equal weight.',fontsize=9,color='#334155')
    save(fig,out/'figures'/f'{stage}_heatmap_atlas.png')
# Route metrics by maze, with individual dots, and exit visit counts.
fig,axs=plt.subplots(2,1,figsize=(12,8),height_ratios=[1,1])
for ax,metric,title in zip(axs,['solution_path_dwell_pct','route_cell_coverage_pct'],['Fixation dwell on the solution route','Solution-route cells inspected']):
    for j,vid in enumerate(colors):
        sub=valid[valid.video_type==vid]
        offset=(-.13 if j==0 else .13)
        for pos in range(1,7):
            g=sub[sub.maze_position==pos]
            vals=g[metric].to_numpy()
            ax.scatter(np.full(len(vals),pos+offset)+np.linspace(-.035,.035,len(vals)),vals,color=colors[vid],s=23,alpha=.52,zorder=3)
            ax.scatter(pos+offset,vals.mean(),color=colors[vid],s=95,edgecolor='white',linewidth=1.2,zorder=4)
        ax.plot([],[],marker='o',color=colors[vid],ls='',label=vid)
    ax.axvline(3.5,ls='--',color='#8996A2')
    ax.set(xticks=np.arange(1,7),xticklabels=[f'Maze {i}' for i in range(1,7)],ylabel='Percent (%)',ylim=(-3,103))
    ax.set_title(title,loc='left',fontweight='bold',fontsize=14);ax.grid(axis='y',alpha=.24);ax.spines[['top','right']].set_visible(False)
    ax.legend(frameon=False,loc='upper right')
fig.suptitle('How closely did gaze follow the solved route?',x=.065,ha='left',fontsize=20,fontweight='bold')
fig.text(.065,.012,'Small dots: participant trials. Large dots: group mean. Dwell denominator = fixation time inside maze excluding S. Paths are different across maze positions.',fontsize=9,color='#334155')
fig.tight_layout(rect=(0,.055,1,.93));save(fig,out/'figures'/'route_alignment_comparison.png')
# Exit AOI chart explicitly differentiates matching, other and no evidence.
fig,axs=plt.subplots(2,1,figsize=(12,6.7),sharex=True)
for ax,vid in zip(axs,colors):
    gg=summ[summ.video_type==vid].sort_values('maze_position')
    counts=gg.n_usable.to_numpy()
    yes=gg.n_late_exit_aoi_matches_solution.to_numpy()
    other=gg.n_late_exit_aoi_observed.to_numpy()-yes
    none=counts-yes-other
    bottom=np.zeros(len(gg))
    for arr,label,col in [(yes,'Correct exit viewed','#168D82'),(other,'Other exit viewed','#E6A43A'),(none,'No late exit observed','#BCC5CD')]:
        v=100*arr/counts
        ax.bar(gg.maze_position,v,bottom=bottom,color=col,width=.58,label=label)
        for x,y,b,k,n in zip(gg.maze_position,v,bottom,arr,counts):
            if k:ax.text(x,b+y/2,f'{k}/{n}',ha='center',va='center',fontsize=10,color='#21313C',weight='bold')
        bottom+=v
    ax.set(ylabel='Usable trials (%)',ylim=(0,100),xticks=np.arange(1,7));ax.axvline(3.5,ls='--',color='#8895A1');ax.set_title(vid,loc='left',fontweight='bold',color=colors[vid]);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15)
axs[-1].set_xticklabels([f'Maze {i}' for i in range(1,7)])
fig.suptitle('Last exit-area fixation in the final second',fontsize=20,fontweight='bold',x=.065,ha='left')
handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.55,.922),ncol=3,frameon=False)
fig.text(.065,.015,'This is gaze evidence only: a viewed exit is not a chosen answer. Missing late exit-area fixation is unclassified, not an error.',fontsize=10,color='#334155')
fig.tight_layout(rect=(0,.06,1,.88));save(fig,out/'figures'/'late_exit_gaze_comparison.png')
# Participant-weighted paired proportions: location of dwell excluding S and outside.
fig,ax=plt.subplots(figsize=(10.5,5.7))
groups=[('Brainrot','Pre'),('Brainrot','Post'),('Neutral','Pre'),('Neutral','Post')]
x=np.array([0,1,2.6,3.6]);bottom=np.zeros(4)
for metric,label,col in [('solution_path_dwell_pct','Solution route','#0E97A7'),('reachable_detour_dwell_pct','Reachable detour','#A6B4C2'),('unreachable_region_dwell_pct','Unreachable region','#D65A43')]:
    vals=[]
    for vid,st in groups:
        row=paired[(paired.video_type==vid)&(paired.metric==metric)].iloc[0]
        vals.append(row.pre_mean if st=='Pre' else row.post_mean)
    vals=np.array(vals)
    ax.bar(x,vals,bottom=bottom,width=.64,label=label,color=col)
    for xx,v,b in zip(x,vals,bottom):
        if v>3:ax.text(xx,b+v/2,f'{v:.1f}%',ha='center',va='center',fontsize=13,weight='bold',color='white' if col!='#A6B4C2' else '#233140')
    bottom+=vals
ax.set(xticks=x,xticklabels=['Brainrot\nBefore','Brainrot\nAfter','Neutral\nBefore','Neutral\nAfter'],ylim=(0,100),ylabel='Non-start maze fixation dwell (%)')
ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.suptitle('Where did participants spend their fixation time?',fontsize=20,x=.07,ha='left',fontweight='bold')
fig.legend(*ax.get_legend_handles_labels(),ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.54,.91))
fig.text(.07,.012,'Paired n=3 per group. Regions are determined by maze geometry, not recorded responses. Comparing different pre/post maze images is exploratory.',fontsize=9,color='#334155')
fig.tight_layout(rect=(0,.06,1,.85));save(fig,out/'figures'/'route_region_dwell_pre_post.png')
print('ANSWER KEY')
print(pd.DataFrame(answer).to_string(index=False))
print('\nGROUP SUMMARY')
print(summ.round(1).to_string(index=False))
print('\nPAIRED')
print(paired.round(2).to_string(index=False))
print('\nLATE EXIT')
print(valid.groupby('video_type').agg(n=('participant_id','size'),correct_seen=('correct_exit_seen','sum'),late_observed=('late_exit_matches_solution','count'),late_correct=('late_exit_matches_solution','sum')))
print('Common heatmap scale max:',VMAX)
