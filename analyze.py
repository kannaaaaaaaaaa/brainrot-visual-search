from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy import stats, ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

p=argparse.ArgumentParser()
p.add_argument('--input-dir',type=Path,default=Path('.'))
p.add_argument('--output-dir',type=Path,default=Path('brainrot_analysis'))
args=p.parse_args()
out=args.output_dir
(out/'data').mkdir(parents=True,exist_ok=True)
(out/'figures').mkdir(parents=True,exist_ok=True)
def read(name):
    return pd.read_csv(args.input_dir/f'all_{name}.xls',sep='\t',encoding='utf-16',na_values=['.'],low_memory=False)
m,f,s=map(read,['messages','fixations','samples'])
keys=['RECORDING_SESSION_LABEL','TRIAL_INDEX']
maze_re=r'^maze_s\d+_\d+\.png$'
assert m.duplicated(keys+['CURRENT_MSG_INDEX']).sum()==0
assert s.duplicated(keys+['TIMESTAMP']).sum()==0
assert f.duplicated().sum()==0
assert m.groupby(keys).video_type.nunique().max()==1
assert (m.groupby(keys).size().index==s.groupby(keys).size().index).all()
assert (m.groupby(keys).size().index==f.groupby(keys).size().index).all()
assert set(m.IP_LABEL)=={'Full Trial Period'}
windows=[]; metrics=[]; samples=[]; fixes=[]; saccades=[]
for (pid,block),g in m.groupby(keys):
    g=g.sort_values('CURRENT_MSG_TIME')
    onset=g[g.CURRENT_MSG_TEXT.str.match(maze_re,na=False)]
    assert len(onset)==3
    origin=int(g.TRIAL_START_TIME.iloc[0])
    start=onset.CURRENT_MSG_TIME.to_numpy(dtype=int)
    end=np.r_[start[1:],int(g.IP_END_TIME.iloc[0])-origin]
    assert np.all(end>start)
    ss=s[(s.RECORDING_SESSION_LABEL==pid)&(s.TRIAL_INDEX==block)].sort_values('TIMESTAMP').copy()
    ff=f[(f.RECORDING_SESSION_LABEL==pid)&(f.TRIAL_INDEX==block)].sort_values('CURRENT_FIX_START').copy()
    assert ss.video_type.nunique()==ff.video_type.nunique()==1 and ss.video_type.iloc[0]==ff.video_type.iloc[0]==g.video_type.iloc[0]
    ss['relative_ms']=ss.TIMESTAMP-origin
    step=int(ss.TIMESTAMP.diff().median())
    ss['valid_gaze']=ss.AVERAGE_GAZE_X.between(0,1919)&ss.AVERAGE_GAZE_Y.between(0,1079)&(ss.AVERAGE_IN_BLINK==0)
    ss['valid_pupil']=ss.valid_gaze&(ss.AVERAGE_PUPIL_SIZE>0)
    ff['fix_end_ms']=ff.CURRENT_FIX_START+ff.CURRENT_FIX_DURATION
    ff['valid_location']=ff.CURRENT_FIX_X.between(0,1919)&ff.CURRENT_FIX_Y.between(0,1079)
    for j,(a,b,img) in enumerate(zip(start,end,onset.CURRENT_MSG_TEXT)):
        maze=(block-1)*3+j+1
        stage='Pre' if block==1 else 'Post'
        meta={'participant_id':pid,'condition':g.condition.iloc[0],'video_type':g.video_type.iloc[0],'block':block,'stage':stage,'maze_position':maze,'position_in_block':j+1,'maze_image':img}
        win={**meta,'start_relative_ms':a,'end_relative_ms':b,'start_absolute_ms':origin+a,'end_absolute_ms':origin+b,'display_time_s':(b-a)/1000,'end_source':'next_image_onset' if j<2 else 'block_recording_end','eye_tracked':ss.EYE_TRACKED.iloc[0],'sample_interval_ms':step}
        windows.append(win)
        seg=ss[(ss.relative_ms>=a)&(ss.relative_ms<b)].copy()
        seg['maze_time_ms']=seg.relative_ms-a
        # Keep original out-of-bounds/missing gaze values with flags, not interpolation.
        for k,v in meta.items(): seg[k]=v
        samples.append(seg[[*meta,'TIMESTAMP','relative_ms','maze_time_ms','EYE_TRACKED','AVERAGE_GAZE_X','AVERAGE_GAZE_Y','AVERAGE_PUPIL_SIZE','AVERAGE_IN_SACCADE','AVERAGE_IN_BLINK','valid_gaze','valid_pupil']])
        # Only fully contained fixation events; crossing boundaries are not attributed to either maze.
        fs=ff[(ff.CURRENT_FIX_START<b)&(ff.fix_end_ms>a)].copy()
        fs['fully_contained']=(fs.CURRENT_FIX_START>=a)&(fs.fix_end_ms<=b)
        fs['valid_fixation']=fs.fully_contained&fs.valid_location&(fs.CURRENT_FIX_DURATION>0)
        fs['maze_time_ms']=fs.CURRENT_FIX_START-a
        for k,v in meta.items(): fs[k]=v
        fixes.append(fs[[*meta,'CURRENT_FIX_START','fix_end_ms','maze_time_ms','CURRENT_FIX_DURATION','CURRENT_FIX_X','CURRENT_FIX_Y','CURRENT_FIX_PUPIL','fully_contained','valid_location','valid_fixation']])
        ok=fs[fs.valid_fixation]
        valid_secs=seg.valid_gaze.sum()*step/1000
        # Gaze flags mark saccade runs, not event reports. Require valid, non-blink
        # endpoints just before/after run; permit up to 3 samples of unknown flag.
        t=seg.relative_ms.to_numpy(); x=seg.AVERAGE_GAZE_X.to_numpy(); y=seg.AVERAGE_GAZE_Y.to_numpy()
        v=seg.valid_gaze.to_numpy(); flag=seg.AVERAGE_IN_SACCADE.to_numpy()
        one=flag==1
        starts=np.flatnonzero(one&~np.r_[False,one[:-1]])
        ends=np.flatnonzero(one&~np.r_[one[1:],False])
        amps=[]
        for l,r in zip(starts,ends):
            if l==0 or r==len(seg)-1 or not v[l:r+1].all() or (np.diff(t[l:r+1])>step*1.5).any(): continue
            before=next((k for k in range(l-1,max(-1,l-4),-1) if flag[k]==0 and v[k]),None)
            after=next((k for k in range(r+1,min(len(t),r+4)) if flag[k]==0 and v[k]),None)
            if before is None or after is None: continue
            if one[before:l].any() or one[r+1:after+1].any() or not v[before:after+1].all() or (np.diff(t[before:after+1])>step*1.5).any(): continue
            amp=float(np.hypot(x[after]-x[before],y[after]-y[before]))
            amps.append(amp)
            saccades.append({**meta,'run_start_maze_ms':t[l]-a,'run_end_maze_ms':t[r]-a,'amplitude_proxy_px':amp})
        # Revisit proxy: a fixation within 50 px of any earlier fixation other
        # than its immediately preceding fixation. This isn't AOI verification.
        coords=ok[['CURRENT_FIX_X','CURRENT_FIX_Y']].to_numpy()
        revisit=sum(np.any(np.linalg.norm(coords[:k-1]-coords[k],axis=1)<=50) for k in range(2,len(coords)))
        coverage=seg.valid_gaze.mean()
        expected=(b-a)/step
        metrics.append({**win,'timing_proxy_s':(b-a)/1000,'rt_s':np.nan,'accuracy':np.nan,'engagement':np.nan,'stimulation':np.nan,
            'samples_total':len(seg),'sample_count_expected_approx':expected,'valid_gaze_samples':int(seg.valid_gaze.sum()),'valid_gaze_pct':100*coverage,
            'valid_gaze_s':valid_secs,'gaze_quality_pass':coverage>=.70,'fixations_overlapping':len(fs),'fixations_cross_boundary':int((~fs.fully_contained).sum()),
            'fixations_included':len(ok),'mean_fixation_ms':ok.CURRENT_FIX_DURATION.mean(),'median_fixation_ms':ok.CURRENT_FIX_DURATION.median(),
            'fixation_rate_hz':len(ok)/valid_secs if valid_secs else np.nan,
            'saccade_runs_included':len(amps),'saccade_rate_proxy_hz':len(amps)/valid_secs if valid_secs else np.nan,
            'saccade_amplitude_proxy_px':np.mean(amps) if amps else np.nan,
            'revisit_count_50px':revisit,'revisit_pct_50px':100*revisit/(len(ok)-2) if len(ok)>2 else np.nan,
            'mean_pupil_raw':seg.loc[seg.valid_pupil,'AVERAGE_PUPIL_SIZE'].mean()})
trial=pd.DataFrame(metrics).sort_values(['participant_id','maze_position'])
window=pd.DataFrame(windows)
sample=pd.concat(samples,ignore_index=True)
fix=pd.concat(fixes,ignore_index=True)
sac=pd.DataFrame(saccades)
assert len(trial)==42 and trial.groupby('participant_id').maze_position.nunique().eq(6).all()
assert sample.duplicated(['participant_id','TIMESTAMP']).sum()==0
assert (trial.samples_total.sum()==len(sample)) and trial.fixations_included.sum()==fix.valid_fixation.sum()
assert trial.saccade_runs_included.sum()==len(sac)
assert (trial.valid_gaze_samples.sum()==sample.valid_gaze.sum())
# Baseline-normalize pupil by participant with matched tracking-eye mode.
eye_stable=trial.groupby('participant_id').eye_tracked.nunique().eq(1)
trial['pupil_eye_mode_stable']=trial.participant_id.map(eye_stable)
base=trial[(trial.stage=='Pre')&trial.gaze_quality_pass].groupby('participant_id').mean_pupil_raw.mean()
trial['pupil_change_pct']=100*(trial.mean_pupil_raw/trial.participant_id.map(base)-1)
trial.loc[~trial.pupil_eye_mode_stable,'pupil_change_pct']=np.nan
# Keep all raw metrics. Analysis uses gaze quality pass; 2 or more usable trials per
# participant-stage and paired participants only for pre/post group summaries.
cols={'timing_proxy_s':'Maze-display time (s)','mean_fixation_ms':'Mean fixation duration (ms)','fixation_rate_hz':'Fixations / valid gaze second','saccade_rate_proxy_hz':'Detected saccade runs / valid gaze second','saccade_amplitude_proxy_px':'Saccade displacement proxy (px)','revisit_pct_50px':'Spatial revisit proxy (%)','pupil_change_pct':'Pupil change from baseline (%)','valid_gaze_pct':'Valid gaze (%)'}
always=['timing_proxy_s','valid_gaze_pct']
parts=[]
for (pid,video,stage),g in trial.groupby(['participant_id','video_type','stage']):
    row={'participant_id':pid,'video_type':video,'stage':stage,'n_mazes':len(g),'n_gaze_quality_pass':int(g.gaze_quality_pass.sum())}
    for c in cols:
        q=g if c in always else g[g.gaze_quality_pass]
        row[c]=q[c].mean() if q[c].notna().sum()>=2 else np.nan
        row[c+'_n']=q[c].notna().sum()
    parts.append(row)
participant=pd.DataFrame(parts)
def pair_for(metric,video):
    x=participant[participant.video_type==video].pivot(index='participant_id',columns='stage',values=metric)
    return x[['Pre','Post']].dropna()
def ci(a):
    a=np.asarray(a,dtype=float); n=len(a)
    return stats.t.ppf(.975,n-1)*a.std(ddof=1)/np.sqrt(n) if n>1 else np.nan
results=[]
for metric,label in cols.items():
    groups={}
    for video in ['Brainrot','Neutral']:
        a=pair_for(metric,video)
        change=a.Post-a.Pre
        groups[video]=change
        results.append({'metric':metric,'label':label,'video_type':video,'paired_n':len(a),'pre_mean':a.Pre.mean(),'post_mean':a.Post.mean(),'pre_ci95_halfwidth':ci(a.Pre),'post_ci95_halfwidth':ci(a.Post),'mean_change':change.mean(),'change_ci95_halfwidth':ci(change),'relative_change_pct':100*change.mean()/a.Pre.mean() if a.Pre.mean()!=0 and metric!='pupil_change_pct' else np.nan})
    results.append({'metric':metric,'label':label,'video_type':'Brainrot minus Neutral change','paired_n':len(groups['Brainrot'])+len(groups['Neutral']),'mean_change':groups['Brainrot'].mean()-groups['Neutral'].mean()})
summary=pd.DataFrame(results)

m.to_csv(out/'data'/'clean_messages.csv',index=False)
window.to_csv(out/'data'/'maze_windows.csv',index=False)
trial.to_csv(out/'data'/'trial_metrics.csv',index=False)
participant.to_csv(out/'data'/'participant_stage_metrics.csv',index=False)
summary.to_csv(out/'data'/'group_summary.csv',index=False)
sample.to_csv(out/'data'/'maze_samples.csv.gz',index=False,compression='gzip')
fix.to_csv(out/'data'/'maze_fixations.csv',index=False)
sac.to_csv(out/'data'/'detected_saccade_runs.csv',index=False)
# Matplotlib visual design.
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#202b3a','xtick.color':'#49586b','ytick.color':'#49586b','axes.titleweight':'bold','figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})
C={'Brainrot':'#DD553A','Neutral':'#1D8096'}
def style(ax):
    ax.set_axisbelow(True); ax.grid(axis='y',color='#DDE4EA',linewidth=.8)
    ax.spines[['left','bottom']].set_color('#B0BCC8')
def save(fig,name):
    fig.savefig(out/'figures'/f'{name}.png',dpi=220,bbox_inches='tight',pad_inches=.22)
    plt.close(fig)
def legend(fig):
    fig.legend(handles=[Line2D([0],[0],color=C[v],marker='o',lw=2.6,label=v if v=='Brainrot' else 'Neutral / ASMR') for v in C],loc='upper right',bbox_to_anchor=(.98,.99),frameon=False)
def paired(ax,metric,ylab):
    for i,(video,color) in enumerate(C.items()):
        a=pair_for(metric,video)
        off=(-.055 if i==0 else .055)
        for r in a.itertuples(): ax.plot(np.array([0,1])+off,[r.Pre,r.Post],color=color,alpha=.32,marker='o',ms=4,lw=1.3)
        if len(a): ax.plot(np.array([0,1])+off,[a.Pre.mean(),a.Post.mean()],color=color,marker='o',lw=3.0,ms=9,label=f'{video} (n={len(a)})')
    ax.set(xticks=[0,1],xticklabels=['Before','After'],ylabel=ylab,xlim=(-.22,1.22)); style(ax); ax.legend(frameon=False,fontsize=9)
fig,ax=plt.subplots(figsize=(8.5,5))
paired(ax,'timing_proxy_s','Average maze-display time (s)')
ax.set_title('Maze time before and after the videos',loc='left',pad=14)
fig.text(.12,.01,'Thin lines = participants; thick lines = group means. Timing proxy, not confirmed correct-response RT.',fontsize=9,color='#49586b')
fig.tight_layout(rect=(0,.05,1,1));save(fig,'01_maze_time_pre_post')
fig,axs=plt.subplots(1,3,figsize=(14,4.8))
for ax,metric,lab,title in zip(axs,['mean_fixation_ms','saccade_rate_proxy_hz','saccade_amplitude_proxy_px'],['Milliseconds','Detected runs / valid gaze s','Pixel displacement'],['Fixation duration','Saccade rate (proxy)','Saccade amplitude (proxy)']):
    paired(ax,metric,lab);ax.set_title(title,loc='left')
fig.suptitle('How did visual search change?',x=.06,ha='left',fontsize=19,fontweight='bold')
fig.text(.06,.015,'Paired participants with at least 2 valid mazes per block; valid gaze ≥70%. Saccade measures are derived from sample flags.',fontsize=10,color='#49586b')
fig.tight_layout(rect=(0,.065,1,.91));save(fig,'02_eye_movement_changes')
fig,axs=plt.subplots(1,2,figsize=(12,5))
for ax,metric,ylab in zip(axs,['timing_proxy_s','mean_fixation_ms'],['Maze-display time (s)','Mean fixation duration (ms)']):
    legend_labels=[]
    for vid,color in C.items():
        d=trial[trial.video_type==vid]
        if metric!='timing_proxy_s':d=d[d.gaze_quality_pass]
        agg=d.groupby('maze_position')[metric].agg(['mean','count'])
        for block in [range(1,4),range(4,7)]:
            temp=agg.reindex(block);ax.plot(temp.index,temp['mean'],color=color,marker='o',lw=2.6)
            for x,row in temp.iterrows():
                if pd.notna(row['mean']):ax.annotate(f'n={int(row["count"])}',(x,row['mean']),xytext=(0,9 if vid=='Brainrot' else -14),textcoords='offset points',ha='center',fontsize=8,color=color)
    ax.axvline(3.5,color='#7D8B99',lw=1.2,ls='--');ax.set(xticks=range(1,7),xlabel='Maze position',ylabel=ylab);style(ax)
    ax.text(3.5,.99,'VIDEO',transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=9,color='#49586b',bbox={'facecolor':'white','edgecolor':'none','pad':2})
fig.suptitle('What happens across the six mazes?',x=.06,ha='left',fontsize=18,fontweight='bold');legend(fig)
fig.text(.06,.01,'Group means at each position; n = participants with usable values. Maze images differ between positions, so this cannot isolate wearing-off.',fontsize=9,color='#49586b')
fig.tight_layout(rect=(0,.06,1,.9));save(fig,'03_maze_sequence')
fig,axs=plt.subplots(1,2,figsize=(10,4.7))
paired(axs[0],'revisit_pct_50px','Revisit proxy (%)');axs[0].set_title('Spatial revisits (50 px)',loc='left')
paired(axs[1],'pupil_change_pct','Change relative to pre (%)');axs[1].set_title('Pupil size (exploratory)',loc='left')
fig.suptitle('Exploratory search strategy and pupil response',x=.06,ha='left',fontsize=17,fontweight='bold')
fig.text(.06,.01,'Revisits are spatial proximity, not confirmed dead ends. Pupil excludes a participant whose tracked-eye mode changed.',fontsize=9,color='#49586b')
fig.tight_layout(rect=(0,.06,1,.90));save(fig,'04_exploratory_gaze')
# Heatmaps: each participant contributes a unit-mass fixation-duration density;
# compare same post image by group, common scale across all panels.
eligible=trial[trial.gaze_quality_pass][['participant_id','maze_position']]
fx=fix[fix.valid_fixation].merge(eligible,on=['participant_id','maze_position'],how='inner')
dens={}; counts={}
for pos in (4,5,6):
    for vid in C:
        a=fx[(fx.maze_position==pos)&(fx.video_type==vid)]
        hists=[]
        for pid,g in a.groupby('participant_id'):
            h,_,_=np.histogram2d(g.CURRENT_FIX_Y,g.CURRENT_FIX_X,bins=(54,96),range=((0,1080),(0,1920)),weights=g.CURRENT_FIX_DURATION)
            if h.sum()>0: hists.append(ndimage.gaussian_filter(h/h.sum(),sigma=1.6))
        dens[(pos,vid)]=np.mean(hists,axis=0) if hists else np.zeros((54,96))
        counts[(pos,vid)]=len(hists)
fig,axs=plt.subplots(3,2,figsize=(10,10),layout='constrained')
vmax=max(h.max() for h in dens.values())
for j,pos in enumerate((4,5,6)):
    for i,vid in enumerate(C):
        ax=axs[j,i]
        im=ax.imshow(dens[(pos,vid)],extent=(0,1920,1080,0),cmap='magma',vmin=0,vmax=vmax,interpolation='bilinear')
        ax.set_title(f'Maze {pos} • {vid} (n={counts[(pos,vid)]})',color=C[vid],loc='left',fontsize=10);ax.set(xticks=[],yticks=[])
        for sp in ax.spines.values():sp.set_visible(False)
fig.suptitle('Post-video gaze density on identical maze images\nScreen coordinates only — maze backgrounds not supplied',fontsize=17,fontweight='bold')
fig.colorbar(im,ax=axs,label='Participant-normalized fixation dwell density',shrink=.65)
save(fig,'05_post_maze_heatmaps')
# Scanpath for closest-to-group-median timing, qualifying participants in maze 4.
fig,axs=plt.subplots(1,2,figsize=(12,5))
for ax,vid in zip(axs,C):
    t=trial[(trial.maze_position==4)&(trial.video_type==vid)&trial.gaze_quality_pass]
    if len(t):
        chosen=t.loc[(t.timing_proxy_s-t.timing_proxy_s.median()).abs().idxmin()]
        a=fx[(fx.participant_id==chosen.participant_id)&(fx.maze_position==4)].sort_values('CURRENT_FIX_START')
        x=a.CURRENT_FIX_X;y=a.CURRENT_FIX_Y
        ax.plot(x,y,color=C[vid],lw=1.1,alpha=.65)
        ax.scatter(x,y,s=np.clip(a.CURRENT_FIX_DURATION/2,12,220),facecolor=C[vid],edgecolor='white',alpha=.68)
        for k,(xx,yy) in enumerate(zip(x,y),1):
            if k in [1,len(x)] or k%5==0: ax.annotate(str(k),(xx,yy),xytext=(4,4),textcoords='offset points',fontsize=8)
        ax.set_title(f'{vid}: {chosen.participant_id} ({chosen.timing_proxy_s:.1f}s)',loc='left',color=C[vid]);ax.set(xlim=(0,1920),ylim=(1080,0),aspect='equal',xlabel='Screen x (px)',ylabel='Screen y (px)');ax.grid(alpha=.2)
fig.suptitle('Example scanpaths for Maze 4',x=.06,ha='left',fontsize=18,fontweight='bold')
fig.text(.06,.01,'Selected nearest to each group’s median display time among usable trials. Circle area reflects fixation duration. No maze overlay available.',fontsize=9,color='#49586b')
fig.tight_layout(rect=(0,.06,1,.9));save(fig,'06_example_scanpaths')

# Quality chart: do not conceal missing data.
fig,ax=plt.subplots(figsize=(9,4.6))
quality=trial.pivot(index='participant_id',columns='maze_position',values='valid_gaze_pct')
quality=quality.reindex(trial[['participant_id','video_type']].drop_duplicates().sort_values(['video_type','participant_id']).participant_id)
im=ax.imshow(quality,cmap='RdYlGn',vmin=0,vmax=100,aspect='auto')
for i,pid in enumerate(quality.index):
    for j in range(6):
        value=quality.iloc[i,j]
        ax.text(j,i,f'{value:.0f}%',ha='center',va='center',color='white' if value>87 or value<15 else '#17252e',fontsize=10)
ax.axvline(2.5,color='white',lw=3)
ax.set(xticks=range(6),xticklabels=[f'Maze {i}' for i in range(1,7)],yticks=range(len(quality)),yticklabels=[f'{pid} ({trial.loc[trial.participant_id==pid,"video_type"].iloc[0]})' for pid in quality.index]);ax.set_title('Usable gaze coverage by participant and maze',loc='left',pad=12)
fig.colorbar(im,ax=ax,label='Valid gaze (%)');fig.tight_layout();save(fig,'07_gaze_quality')

# Sensitivity analysis: repeat paired stage change with alternate quality cutoffs. NOt for inference; descriptive only.
sensitivity=[]
for cutoff in [0,60,70,80]:
    subset=trial[trial.valid_gaze_pct>=cutoff]
    for metric in ['mean_fixation_ms','saccade_rate_proxy_hz','saccade_amplitude_proxy_px','revisit_pct_50px']:
        tmp=subset.groupby(['participant_id','video_type','stage'])[metric].agg(['mean','count']).reset_index()
        tmp.loc[tmp['count']<2,'mean']=np.nan
        wide=tmp.pivot(index=['participant_id','video_type'],columns='stage',values='mean').dropna()
        wide['change']=wide.Post-wide.Pre
        for vid in C:
            ch=wide.loc[wide.index.get_level_values('video_type')==vid,'change']
            sensitivity.append({'gaze_cutoff_pct':cutoff,'trials_passing':len(subset),'metric':metric,'video_type':vid,'paired_n':len(ch),'mean_change':ch.mean()})
pd.DataFrame(sensitivity).to_csv(out/'data'/'quality_sensitivity.csv',index=False)
# Change estimates with participant-level 95% t intervals (descriptive, small n).
fig,axs=plt.subplots(2,2,figsize=(11,7))
for ax,metric,unit,title in zip(axs.ravel(),['timing_proxy_s','mean_fixation_ms','saccade_rate_proxy_hz','saccade_amplitude_proxy_px'],['Seconds','Milliseconds','Runs / valid gaze s','Pixels'],['Maze-display time','Fixation duration','Saccade rate proxy','Saccade amplitude proxy']):
    ax.axvline(0,color='#8897A5',linestyle='--',lw=1)
    for i,vid in enumerate(C):
        r=summary[(summary.metric==metric)&(summary.video_type==vid)].iloc[0]
        ax.errorbar(r.mean_change,i,xerr=r.change_ci95_halfwidth,color=C[vid],fmt='o',ms=8,capsize=4,lw=2)
    ax.set(yticks=[0,1],yticklabels=['Brainrot','Neutral'],xlabel=unit,ylim=(-.5,1.5));ax.invert_yaxis();ax.set_title(title,loc='left');ax.grid(axis='x',color='#E5E9EE')
fig.suptitle('Post-video change with uncertainty',x=.08,ha='left',fontsize=18,fontweight='bold')
fig.text(.08,.01,'Dots: mean paired change (post minus pre). Bars: 95% t intervals; n=4/3 for timing and 3/3 for gaze. Descriptive, not causal.',fontsize=9,color='#49586b')
fig.tight_layout(rect=(0,.05,1,.93));save(fig,'08_changes_with_confidence_intervals')
print('SOURCE' ,len(m),len(f),len(s),'MAZE',len(trial),'samples kept',len(sample),'fixation rows',len(fix),'included',fix.valid_fixation.sum(),'saccade runs',len(sac))
print(trial[['participant_id','video_type','maze_position','timing_proxy_s','valid_gaze_pct','mean_fixation_ms','saccade_rate_proxy_hz','saccade_amplitude_proxy_px','gaze_quality_pass']].round(2).to_string(index=False))
print(summary[['metric','video_type','paired_n','pre_mean','post_mean','mean_change','change_ci95_halfwidth','relative_change_pct']].round(2).to_string(index=False))
