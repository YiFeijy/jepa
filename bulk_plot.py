"""Compare sequential data expansions relative to the same K4 control."""
import tempfile,os
os.environ.setdefault('MPLCONFIGDIR',tempfile.mkdtemp())
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
import pandas as pd
import numpy as np
from src.kconfig import QUADRANTS,QUADRANT_LABELS_ZH,PROJECT_DIR

def font(n):
    return FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',size=n)
out=PROJECT_DIR/'out_bulk'
d=pd.read_csv(out/'contrasts.csv')
fig,axes=plt.subplots(1,5,figsize=(14.6,5.6))
fig.subplots_adjust(left=.091,right=.985,top=.71,bottom=.19,wspace=.23)
ink='#162f48'
fig.text(.034,.9,'增加训练数据后，给药前预测改善了多少？',fontproperties=font(19),color=ink)
fig.text(.034,.83,'均与原 K4 比较。向右为改善，横线为按化学组配对重抽的 95% 区间。各列采用各自的原始量纲。',fontproperties=font(11),color='#4d6575')
series=[('bulk','扩展预训练','#276399'),('pairs','再增加剂量配对','#c65e28'),('all','再增加表达监督','#008174'),('joint','再加入单次测量配对','#784394')]
fig.legend([Line2D([0],[0],color=c,marker='o') for _,_,c in series],[v for _,v,_ in series],ncol=4,frameon=False,loc='upper right',bbox_to_anchor=(.985,.95),prop=font(10))
items=[('expression24_pcc','表达 PCC 增量'),('ctrp_pv72_mae','CTRP 误差降幅'),('prism_lfc120_mae','PRISM 误差降幅'),('hms_r72_mae','HMS 计数误差降幅'),('hms_g_rel_mae','HMS 生长误差降幅')]
for i,(ax,(key,title)) in enumerate(zip(axes,items)):
    ax.set_title(title,fontproperties=font(12),color=ink,pad=10)
    ax.axvline(0,ls='--',color='#8594a1',lw=1)
    limit=0
    for v,(arm,_,color) in enumerate(series):
        rows=d[(d.metric==key)&(d.contrast==f'pure_{arm}_minus_k4')].set_index('quadrant')
        vals=rows.loc[list(QUADRANTS),['low','delta','high']].to_numpy()*(1 if i==0 else -1)
        limit=max(limit,abs(vals).max()*1.1)
        for j,(lo,point,hi) in enumerate(vals):
            y=3-j+.18*(1.5-v)
            ax.plot([lo,hi],[y,y],color=color,lw=1.55)
            ax.scatter([point],[y],color=color,s=32,edgecolor='white',zorder=3)
    ax.set_xlim(-limit,limit)
    ax.set_ylim(-.48,3.48)
    ax.set_yticks([3,2,1,0],[QUADRANT_LABELS_ZH[q] if i==0 else '' for q in QUADRANTS],fontproperties=font(11))
    ax.spines[:].set_visible(False)
    for j in [.5,1.5,2.5]:ax.axhline(j,color='#e2ebef',lw=.8)
    ax.tick_params(length=0,colors=ink,labelsize=9)
    ax.locator_params(axis='x',nbins=3)
fig.text(.034,.05,'每个模型都使用种子 42，按有效折等权平均。HMS 未见细胞与双冷启动各有 3 个有效折，其余均为 5 折。误差均为 MAE。',fontproperties=font(10),color='#4d6575')
fig.savefig(out/'expansion.png',dpi=155)
fig.savefig('/tmp/bulk_expansion_preview.png',dpi=77)
