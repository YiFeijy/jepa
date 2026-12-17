"""Signed native-unit paired contrasts vs the structurally matched K4 control."""
from pathlib import Path
import os,tempfile
os.environ.setdefault('MPLCONFIGDIR',tempfile.mkdtemp())
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import pandas as pd
import numpy as np
from src.kconfig import OUT_DIR,QUADRANTS,QUADRANT_LABELS_ZH

def font(n):
    return FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',size=n)

d=pd.read_csv(OUT_DIR/'contrasts.csv')
fig,axes=plt.subplots(1,5,figsize=(14,5))
fig.subplots_adjust(left=.083,right=.988,top=.72,bottom=.21,wspace=.25)
ink='#163350'
fig.text(.027,.89,'K=4  /  跨终点教师对给药前预测的影响',fontproperties=font(19),color=ink)
fig.text(.027,.81,'相对同结构关闭教师的对照，向右表示改善。横线为按化学组配对重抽的 95% 区间，每列按原量纲独立标度。',fontproperties=font(11),color='#5a7186')
items=[('expression24_pcc','表达 PCC 增量'),('ctrp_pv72_mae','CTRP 误差降幅'),('prism_lfc120_mae','PRISM 误差降幅'),('hms_r72_mae','HMS 计数误差降幅'),('hms_g_rel_mae','HMS 生长误差降幅')]
for i,(ax,(key,title)) in enumerate(zip(axes,items)):
    ax.set_title(title,fontproperties=font(11),color=ink,pad=9)
    rows=d[(d.metric==key)&(d.contrast=='pure_k4_minus_no_teacher')].set_index('quadrant')
    vals=rows.loc[list(QUADRANTS),['low','delta','high']].to_numpy()*(1 if i==0 else -1)
    limit=abs(vals).max()*1.09
    ax.set_xlim(-limit,limit)
    ax.axvline(0,ls='--',color=ink,lw=1)
    for j,(lo,point,hi) in enumerate(vals):
        y=3-j
        c=('#007c72' if point>0 else '#b65132') if lo*hi>0 else '#788da0'
        ax.plot([lo,hi],[y,y],color=c,lw=2)
        ax.scatter([point],[y],color=c,s=50,edgecolor='white',zorder=3)
    ax.set_ylim(-.45,3.45)
    ax.set_yticks([3,2,1,0],[QUADRANT_LABELS_ZH[q] if i==0 else '' for q in QUADRANTS],fontproperties=font(10))
    ax.spines[:].set_visible(False)
    ax.grid(axis='y',color='#edf0f3')
    ax.tick_params(length=0,colors=ink,labelsize=9)
    ax.locator_params(axis='x',nbins=3)
fig.text(.027,.06,'种子 42，按有效折等权平均。HMS 未见细胞与双冷启动各有 3 个有效折，其余 5 折。误差均为 MAE。',fontproperties=font(10),color='#5a7186')
fig.savefig(OUT_DIR/'teacher.png',dpi=150)
