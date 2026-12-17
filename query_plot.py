"""Separate teacher diagnostics from the much smaller deployment differences."""
import os,tempfile
os.environ.setdefault('MPLCONFIGDIR',tempfile.mkdtemp())
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from pathlib import Path
import numpy as np
import pandas as pd
out=Path(__file__).resolve().parent/'out_query'
def font(n):
    return FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',size=n)
metrics=['expression24_pcc','ctrp_pv72_mae','prism_lfc120_mae','hms_r72_mae','hms_g_rel_mae']
titles=['表达 PCC','CTRP MAE','PRISM MAE','HMS 计数 MAE','HMS 净生长 MAE']
fig,axes=plt.subplots(1,2,figsize=(12,5.5))
fig.subplots_adjust(left=.135,right=.975,bottom=.22,top=.72,wspace=.49)
ink='#17344d'
fig.text(.04,.892,'检索到的响应有用，给药前学生能保留多少？',fontproperties=font(19),color=ink)
fig.text(.04,.814,'教师预训练版 warm    /    向右为改善，横线表示化学组配对重抽的 95% 区间。两图使用不同样本、参照与横轴范围。',fontproperties=font(10),color='#526b80')
t=pd.read_csv(out/'warm_hidden_ci.csv').query('contrast=="retrieved_minus_random_values"').set_index('metric')
s=pd.read_csv(out/'contrasts.csv').query('contrast=="warm_minus_joint" and quadrant=="unseen_cell"').set_index('metric')
for ax,df,base,title in zip(axes,[t,s],[pd.read_csv(out/'warm_hidden.csv',index_col=0).random_values,
    pd.read_csv(out/'summary.csv').query('quadrant=="unseen_cell"').set_index('metric').joint],
    ['教师 · 严格配对上相对打乱响应值','给药前学生 · 未见细胞上相对 joint']):
    ax.set_title(title,fontproperties=font(12),color=ink,pad=13)
    ax.axvline(0,color=ink,ls='--',lw=1)
    for j,k in enumerate(metrics):
        a,b,c=df.loc[k,['low','delta','high']].to_numpy()*(1 if j==0 else -1)*100/base[k]
        y=4-j
        col='#768b9c' if a*c<=0 else ('#007c74' if b>0 else '#b55135')
        ax.plot([a,c],[y,y],color=col,lw=2)
        ax.scatter([b],[y],s=60,color=col,edgecolor='white',zorder=4)
        ax.text(b,y+.19,f'{b:+.2f}%',fontsize=9,ha='center',color=col)
    ax.set_yticks(range(4,-1,-1),titles,fontproperties=font(10))
    ax.set_ylim(-.35,4.59)
    ax.set_xlabel('相对变化（%）',fontproperties=font(10),color=ink)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,colors=ink)
    ax.grid(axis='y',color='#e8eff4')
fig.text(.038,.055,'以各项参照均值为固定分母缩放差值和区间。PCC 上升或 MAE 下降均为改善。灰色表示区间包含零。',fontproperties=font(10),color='#526b80')
fig.savefig(out/'transfer.png',dpi=155)
fig.savefig('/tmp/jepa_query_check.png',dpi=86)

# Report paired native-unit differences for the four deployment settings.
fig,axes=plt.subplots(1,2,figsize=(12,5.5))
fig.subplots_adjust(left=.16,right=.97,bottom=.23,top=.72,wspace=.28)
fig.text(.04,.89,'全库查询后，表达预测在哪些条件下改善？',fontproperties=font(19),color=ink)
fig.text(.04,.81,'仅使用给药前输入    /    5 折均值差与按化学组配对重抽的 95% 区间。向右为改善，灰色表示区间包含零。',fontproperties=font(10),color='#526b80')
df=pd.read_csv(out/'contrasts.csv').query('metric=="expression24_pcc"')
for ax,arm,title in zip(axes,['joint','warm'],['相对第一阶段 joint','相对抽样教师版 warm']):
    ax.set_title(title,fontproperties=font(12),color=ink,pad=13)
    ax.axvline(0,color=ink,ls='--',lw=1)
    block=df[df.contrast=='sweep_minus_'+arm].set_index('quadrant')
    for y,k in enumerate(['both_unseen','unseen_drug','unseen_cell','unseen_pair']):
        a,b,c=block.loc[k,['low','delta','high']].to_numpy()*1000
        col='#768b9c' if a*c<=0 else ('#007c74' if b>0 else '#b55135')
        ax.plot([a,c],[y,y],color=col,lw=2)
        ax.scatter([b],[y],s=60,color=col,edgecolor='white',zorder=4)
        ax.text(b,y+.17,f'{b:+.3f}',fontsize=10,ha='center',color=col)
    ax.set_yticks(range(4),['细胞与药物均未见','未见药物','未见细胞','未见组合'] if arm=='joint' else ['']*4,fontproperties=font(10))
    ax.set_ylim(-.35,3.59)
    ax.set_xlim(-2.7,2.9)
    ax.set_xlabel('表达 PCC 差值 × 1,000',fontproperties=font(10),color=ink)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,colors=ink)
    ax.grid(axis='y',color='#e8eff4')
fig.text(.04,.055,'各版本独立根据验证集选轮。全库版额外更新检索参数，差值同时受到训练步数和选轮的影响。',fontproperties=font(10),color='#526b80')
fig.savefig(out/'sweep.png',dpi=155)
fig.savefig('/tmp/jepa_sweep_check.png',dpi=86)
