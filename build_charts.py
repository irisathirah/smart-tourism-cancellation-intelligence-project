from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix

BASE=Path(__file__).resolve().parent
ASSETS=BASE/'assets';ASSETS.mkdir(exist_ok=True)
d=pd.read_csv(BASE/'data/powerbi_scored_bookings.csv')
met=json.loads((BASE/'models/metrics.json').read_text())
NAVY='#17324B';TEAL='#147F8F';RED='#E6656F';GOLD='#F0AB4D';GREEN='#21B6A8';GREY='#66798A'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':14,'axes.titleweight':'bold','figure.facecolor':'white','axes.facecolor':'white','axes.edgecolor':'#DDE6EF','xtick.color':GREY,'ytick.color':GREY,'axes.labelcolor':NAVY,'axes.titlecolor':NAVY})

def barlabels(ax, fmt='{:.0f}',dy=3):
 for z in ax.patches:
  if z.get_width()>z.get_height() and z.get_x()==0:continue
  ax.annotate(fmt.format(z.get_height()),(z.get_x()+z.get_width()/2,z.get_height()),xytext=(0,dy),textcoords='offset points',ha='center',fontsize=9,color=NAVY)

def save(fig,name):
 fig.tight_layout(pad=1.5);fig.savefig(ASSETS/name,dpi=180,bbox_inches='tight',facecolor='white');plt.close(fig)

c=d.risk_band.value_counts().reindex(['Low','Medium','High'],fill_value=0)
fig,ax=plt.subplots(figsize=(7.2,3.7));ax.bar(c.index,c.values,color=[GREEN,GOLD,RED],width=.55)
ax.set_title('Risk bands · held-out synthetic bookings');ax.set_ylabel('Bookings');barlabels(ax,fmt='{:.0f}',dy=5)
ax.grid(axis='y',alpha=.14);ax.set_axisbelow(True);save(fig,'risk_distribution.png')

by=d.groupby('hotel_type').is_canceled.mean().sort_values(ascending=False)*100
fig,ax=plt.subplots(figsize=(7.2,3.7));bars=ax.barh(by.index,by.values,color=[TEAL,'#35A6B2','#86CFC8']);ax.invert_yaxis();ax.set_xlabel('Simulated cancellation rate (%)');ax.set_title('Which hotel category has higher cancellations?');ax.set_xlim(0,max(by)*1.26)
for b in bars:ax.text(b.get_width()+.8,b.get_y()+b.get_height()/2,f'{b.get_width():.1f}%',va='center',fontsize=11,color=NAVY)
ax.grid(axis='x',alpha=.12);ax.set_axisbelow(True);save(fig,'hotel_type.png')

by=d.groupby('market_segment').is_canceled.mean().sort_values(ascending=True)*100
fig,ax=plt.subplots(figsize=(7.2,3.7));bars=ax.barh(by.index,by.values,color=[GREEN,'#6BBEBD','#0C9FA8',TEAL,RED]);ax.set_xlabel('Simulated cancellation rate (%)');ax.set_title('Cancellation rate by booking channel');ax.set_xlim(0,max(by)*1.26)
for b in bars:ax.text(b.get_width()+.8,b.get_y()+b.get_height()/2,f'{b.get_width():.1f}%',va='center',fontsize=10,color=NAVY)
ax.grid(axis='x',alpha=.14);ax.set_axisbelow(True);save(fig,'channel_risks.png')

fpr,tpr,_=roc_curve(d.is_canceled,d.cancel_risk_score)
fig,ax=plt.subplots(figsize=(6.1,4.1));ax.plot(fpr,tpr,color=TEAL,lw=3,label=f'Logistic regression (AUC={met["test_auc"]:.3f})');ax.plot([0,1],[0,1],'--',color='#A2B2C1',label='Random classifier');ax.set(xlabel='False Positive Rate',ylabel='True Positive Rate',title='ROC curve on held-out 2026 demo data');ax.legend(fontsize=9,loc='lower right');ax.grid(alpha=.15);save(fig,'roc.png')

cm=confusion_matrix(d.is_canceled,(d.cancel_risk_score>=.5).astype(int),labels=[0,1]);fig,ax=plt.subplots(figsize=(5.4,4.1));im=ax.imshow(cm,cmap='Blues',alpha=.9)
for i in range(2):
 for j in range(2):ax.text(j,i,f'{cm[i,j]:,}',ha='center',va='center',fontsize=20,fontweight='bold',color='white' if cm[i,j]>3000 else NAVY)
ax.set_xticks([0,1],['No cancel','Cancel']);ax.set_yticks([0,1],['No cancel','Cancel']);ax.set_xlabel('Predicted');ax.set_ylabel('Actual');ax.set_title('Confusion matrix @ 0.50 threshold');save(fig,'confusion_matrix.png')

v=d.groupby('hotel_type').gross_value_exposure_myr.sum().sort_values(ascending=False)/1000
fig,ax=plt.subplots(figsize=(7.2,3.7));bars=ax.bar(v.index,v.values,color=[TEAL,'#47B3B6','#84D8D0']);ax.set_ylabel('Model-weighted gross booking value (RM thousands)');ax.set_title('Illustrative gross booking value exposure by category');barlabels(ax,fmt='{:.0f}');ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True);save(fig,'value_exposure.png')

prec,rec,_=precision_recall_curve(d.is_canceled,d.cancel_risk_score)
fig,ax=plt.subplots(figsize=(5.7,4));ax.plot(rec,prec,color=RED,lw=3);ax.axhline(d.is_canceled.mean(),color='#AAC0C9',linestyle='--',label='Positive rate');ax.set_xlim(0,1);ax.set_ylim(0,1);ax.set(xlabel='Recall',ylabel='Precision',title=f'Precision–Recall curve (AP={met["test_average_precision"]:.3f})');ax.legend(fontsize=9);ax.grid(alpha=.15);save(fig,'precision_recall.png')
print('Assets created:',list(map(lambda x:x.name,ASSETS.glob('*.png'))))
