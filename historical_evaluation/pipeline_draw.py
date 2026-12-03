from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
out=Path(__file__).with_name('pipeline.pdf')
fig,ax=plt.subplots(figsize=(11.8,3.3));ax.set_xlim(0,12);ax.set_ylim(0,3.3);ax.axis('off')
def cell(x,y,title,details,fill):
    ax.add_patch(FancyBboxPatch((x,y),2.04,.84,boxstyle='round,pad=.07,rounding_size=.07',ec='#34536e',lw=.9,fc=fill))
    ax.text(x+1.02,y+.61,title,ha='center',va='center',weight='bold',fontsize=9)
    ax.text(x+1.02,y+.30,details,ha='center',va='center',fontsize=7.3)
def arrow(x,y):ax.annotate('',xy=(x+.31,y),xytext=(x,y),arrowprops={'arrowstyle':'->','color':'#34536e','lw':1.4})
xs=[.18,2.56,4.94,7.32,9.7]
upper=[('MIND-small train','news.tsv + behaviors.tsv'),('Parse + tokenize','title, topic IDs, history'),('Sample candidates','1 click + 4 negatives'),('NAML / NRMS','news + user encoders'),('Train model','softmax cross-entropy')]
lower=[('MIND-small dev','impression labels + time'),('Temporal partition','early val / late test'),('Fixed candidates','MostPop / title TF-IDF'),('Optional neural scores','CSV from model inference'),('Evaluation','AUC, MRR, nDCG, CI')]
for x,(a,b) in zip(xs,upper):cell(x,1.85,a,b,'#e5f0f8')
for x,(a,b) in zip(xs,lower):cell(x,.46,a,b,'#f5efe1')
for x in [2.32,4.7,7.08,9.46]:arrow(x,2.27);arrow(x,.88)
ax.text(.2,3.05,'MODEL TRAINING  (supplied code)',weight='bold',fontsize=9,color='#285474')
ax.text(.2,1.53,'INDEPENDENT EVALUATION  (new implementation; no held-out-label fitting)',weight='bold',fontsize=9,color='#886229')
fig.savefig(out,bbox_inches='tight',pad_inches=.1);print(out)
