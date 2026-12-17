"""Generate comparison and ablation figures without mixing inference contracts."""
from pathlib import Path
import tempfile
import os
os.environ.setdefault('MPLCONFIGDIR',tempfile.mkdtemp())
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
import pandas as pd
from src.config import QUADRANTS,QUADRANT_LABELS_ZH
OUT=Path(__file__).resolve().parent/'out'
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
def f(sz):return FontProperties(fname=font,size=sz)
ink='#163350'
slate='#6b7a8a'
def heading(fig,title,sub):
    fig.text(.035,.935,title,color=ink,fontproperties=f(18))
    fig.text(.035,.88,sub,color=slate,fontproperties=f(11))
def dotplot(src,cols,path,title,sub,footer):
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    heading(fig,title,sub)
    for row in range(2):
        keys=cols[row]
        for j,metric in enumerate(['e24_pcc','ctrp_mae']):
            ax=axes[row,j]
            group=src[src.metric==metric]
            ax.set_title(('给药前输入' if row==0 else '允许训练集历史先验')+'   /   '+('表达 PCC 增量' if j==0 else '活力 MAE 降幅'),fontproperties=f(12),color=ink,pad=10)
            ax.axvline(0,color=ink,linestyle='--',linewidth=1)
            for i,q in enumerate(QUADRANTS):
                for a,(key,label,col) in enumerate(keys):
                    z=group[(group.quadrant==q)&(group.contrast==key)].iloc[0]
                    vals=np.array([z.low,z.delta,z.high])*(1 if j==0 else -1)
                    ypos=3-i+(.135 if a==0 else -.135)
                    ax.plot(vals[[0,2]],[ypos,ypos],color=col,lw=1.8)
                    ax.scatter(vals[1],ypos,color=col,edgecolors='white',linewidth=.7,s=51,zorder=3)
            ax.yaxis.set_ticks([3,2,1,0],[QUADRANT_LABELS_ZH[q] for q in QUADRANTS],fontproperties=f(10))
            ax.set_ylim(-.55,3.55)
            ax.spines[:].set_visible(False)
            ax.grid(axis='x',lw=.75,color='#e2e9ef')
            ax.set_axisbelow(True)
            ax.tick_params(length=0,pad=6,colors=ink)
            ax.locator_params(axis='x',nbins=6)
            ax.ticklabel_format(style='plain',axis='x',useOffset=False)
        for k,(_,label,color) in enumerate(keys):
            x=.12+.41*k
            fig.text(x,.825-.395*row,'●',fontsize=11,color=color)
            fig.text(x+.02,.825-.395*row,label,fontproperties=f(10),color=ink)
    fig.text(.04,.028,footer,fontproperties=f(10),color=slate)
    fig.subplots_adjust(top=.757,bottom=.10,hspace=.59,wspace=.33,left=.111,right=.97)
    fig.savefig(OUT/path,dpi=170)
    plt.close(fig)
if __name__=='__main__':
    d=pd.read_csv(OUT/'contrasts.csv')
    dotplot(d,[[('masked_pure_minus_M1','遮蔽训练融合模型相对 M1','#007c72'),('pure_minus_M1','未遮蔽融合模型相对 M1','#c07941')],
               [('masked_prior_minus_M4','遮蔽训练融合模型相对 M4','#007c72'),('prior_minus_M4','未遮蔽融合模型相对 M4','#c07941')]],
            'comparison.png','全量融合实验  /  四种泛化场景','向右表示改善，横线为按化学组配对重抽的 95% 区间。每列分别对比相同输入条件下的历史模型。','五折等权，折内平均三个种子的分数。遮蔽训练为探索性追加实验。')
    if d.contrast.str.endswith('s42').any():
        dotplot(d,[[(p+'_minus_no_jepa_s42','完整方案相对关闭教师损失','#3656aa'),(p+'_minus_fixed_s42','完整方案相对固定潜空间插值','#b04c53')] for p in ('pure','prior')],
            'ablation.png','跨终点教师与可学习插值  /  消融实验','在相同的遮蔽训练条件下比较。向右表示改善，横线为按化学组配对重抽的 95% 区间。','消融仅使用种子 42，跨五折等权平均。教师损失含本端重建、跨端预测和学生潜态对齐。')
