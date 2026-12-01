"""Row-normalized CAER-S confusion-matrix views for Figure 27."""
from pathlib import Path
import pandas as pd,numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt,json
B=Path(__file__).resolve().parent
pred=['Anger','Contempt','Disgust','Fear','Happiness','Neutral','Sadness','Surprise'];ref=[v for v in pred if v!='Contempt'];d=pd.read_csv(B/'caers_emotion_results.csv');assert len(d)==13942 and d.status.eq('ok').all();m=pd.crosstab(d.expected_model_label,d.predicted_label).reindex(index=ref,columns=pred,fill_value=0);m.index.name='ground_truth';orig=pd.read_csv(B/'original_confusion_counts.csv',index_col=0).reindex(index=ref,columns=pred);assert m.equals(orig) or np.array_equal(m.to_numpy(),orig.to_numpy());assert int(m.to_numpy().sum())==13942 and m.Contempt.sum()==591
shared=m.loc[:,ref];square=m.reindex(index=pred);norm=lambda x:x.div(x.sum(axis=1,min_count=1),axis=0)*100
panels=[norm(m),norm(shared),norm(square)];names=['a_full','b_shared','c_square'];forbidden=panels[2].loc['Contempt'];assert forbidden.isna().all();assert np.array_equal(panels[0].to_numpy(),panels[2].loc[ref].to_numpy());assert all(np.allclose(x.dropna(how='all').sum(axis=1),100) for x in panels)
for name,x in zip(names,panels):x.to_csv(B/f'{name}_row_percent.csv',na_rep='N/A')
fig,axs=plt.subplots(3,1,figsize=(10,15),layout='constrained');cmap=plt.colormaps['Blues'].copy();cmap.set_bad('#eeeeee');titles=['(a) All 13,942 predictions','(b) Shared classes: 13,351 predictions','(c) Full predictions; Contempt reference unavailable']
for ax,tab,title in zip(axs,panels,titles):
 im=ax.imshow(np.ma.masked_invalid(tab.to_numpy()),cmap=cmap,vmin=0,vmax=100,aspect='auto');ax.set_title(title);ax.set_xticks(range(len(tab.columns)),tab.columns,rotation=35,ha='right');ax.set_yticks(range(len(tab.index)),tab.index);ax.set_xlabel('Predicted class');ax.set_ylabel('Reference class');
 for i in range(len(tab.index)):
  for j in range(len(tab.columns)):
   v=tab.iloc[i,j];ax.text(j,i,'N/A' if pd.isna(v) else f'{v:.2f}%',ha='center',va='center',fontsize=8,color='white' if pd.notna(v) and v>50 else 'black')
fig.colorbar(im,ax=axs,label='Percent within reference class',shrink=.6);fig.savefig(B/'three_confusion_matrices.png',dpi=180);plt.close(fig)
summary={'full_predictions':int(m.to_numpy().sum()),'contempt_predictions':int(m.Contempt.sum()),'shared_predictions':int(shared.to_numpy().sum()),'correct':int(sum(m.loc[k,k] for k in ref))};summary['accuracy_percent']=100*summary['correct']/summary['full_predictions'];(B/'confusion_matrix_summary.json').write_text(json.dumps(summary,indent=2));print(summary)
