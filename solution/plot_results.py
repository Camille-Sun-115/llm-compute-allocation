"""Standard matplotlib figures (English axes, Chinese captions in report)."""
import os,json
from pathlib import Path
import numpy as np
import pandas as pd
from common import ROOT,OUT,DATA,classic
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.mplconfig'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FIG=ROOT/'figures';FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130,'savefig.dpi':180,'axes.titleweight':'bold'})
COLORS=['#176B87','#D97745','#58946A','#8061A7','#CFAD45']

def save(name):
    plt.savefig(FIG/(name+'.png'),bbox_inches='tight')
    plt.savefig(FIG/(name+'.svg'),bbox_inches='tight')
    plt.close()

def main():
    q=pd.read_csv(OUT/'q1_domain_quality.csv');u=q.query("scope=='union'").sort_values('Q')
    fig,ax=plt.subplots(figsize=(8,4.6));x=np.arange(len(u));old=q.query("scope=='A1'").set_index('domain').loc[u.domain]
    ax.barh(x-.17,old.Q,height=.32,label='A1 sample',color=COLORS[1]);ax.barh(x+.17,u.Q,height=.32,label='Full deduplicated union',color=COLORS[0])
    ax.set(yticks=x,yticklabels=u.domain,xlim=(0,1),xlabel='Operational quality index Q',title='1. Quality by source domain');ax.legend(loc='lower right');fig.tight_layout();save('01_domain_quality')
    d=pd.read_csv(OUT/'q1_predictions_test_1m.csv');fig,ax=plt.subplots(figsize=(6,4.8))
    ax.scatter(d.observed_mean_loss,d.predicted_1m_scale_loss,s=14,alpha=.6,color=COLORS[0]);lo=min(d.observed_mean_loss.min(),d.predicted_1m_scale_loss.min());hi=max(d.observed_mean_loss.max(),d.predicted_1m_scale_loss.max());ax.plot([lo,hi],[lo,hi],ls='--',c='gray')
    ax.set(xlabel='Observed mean validation loss',ylabel='Predicted mean validation loss',title='2. Untouched 1M mixture test (256 recipes)');fig.tight_layout();save('02_mixture_validation')
    m=json.loads((OUT/'q2_model.json').read_text(encoding='utf-8'));b=pd.read_csv(DATA/'B_scaling_laws/pythia_training_log_existing.csv')
    fig,ax=plt.subplots(figsize=(8,4.8))
    for n,g in b.groupby('N_params_B'):
        g=g.sort_values('D_tokens_B');line=ax.plot(g.D_tokens_B,classic(m['theta'],n,g.D_tokens_B),lw=1.4,label=f'{n:.2g}B')[0]
        ax.scatter(g.D_tokens_B.iloc[::8],g.val_loss.iloc[::8],s=8,color=line.get_color())
    ax.set(xscale='log',xlabel='Training tokens (billions)',ylabel='Validation loss',title='3. B1 observations and fitted scaling surface');ax.legend(ncol=4,fontsize=8);fig.tight_layout();save('03_scaling_fit')
    d=pd.read_csv(OUT/'q3_budget_path.csv');fig,axes=plt.subplots(1,3,figsize=(12,3.7))
    for i,(kind,g) in enumerate(d.groupby('cost',sort=False)):
        for ax,col in zip(axes,['N_B','D_B','Q']):ax.plot(g.C_FLOPs,g[col],color=COLORS[i],label=kind,lw=2)
    for ax,col in zip(axes,['Parameters (B)','Tokens (B)','Quality Q']):
        ax.set(xscale='log',xlabel='Total budget (FLOPs)',ylabel=col);ax.grid(alpha=.15)
    axes[0].set_yscale('log');axes[1].set_yscale('log');axes[2].legend(fontsize=8)
    fig.suptitle('4. Resource allocation across budgets (context = 2048)',fontweight='bold');fig.tight_layout();save('04_budget_allocation')
    d=pd.read_csv(OUT/'q3_optimal_allocations.csv').query("cost=='exponential' and C_FLOPs==1e22")
    fig,ax=plt.subplots(figsize=(7,4));x=np.arange(len(d));bottom=np.zeros(len(d))
    for i,(col,label) in enumerate([('train_share','Training'),('attention_share','Attention'),('quality_share','Quality processing')]):
        ax.bar(x,d[col],bottom=bottom,color=COLORS[i],label=label,width=.65);bottom+=d[col].values
    ax.set(xticks=x,xticklabels=d.context.astype(str),xlabel='Context length',ylabel='Budget fraction',title='5. Longer context displaces training budget',ylim=(0,1.18));ax.legend(ncol=3,fontsize=8,loc='upper center');fig.tight_layout();save('05_context_cost')
    d=pd.read_csv(OUT/'q4_frontier_forecast.csv');fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for ax,k in zip(axes,['pretrained','posttrained']):
        for i,(scenario,g) in enumerate(d[d.kind.eq(k)].groupby('scenario')):
            ax.plot(g.horizon_months,g.frontier_p95,marker='o',label=scenario.replace('_',' '),color=COLORS[i]);ax.fill_between(g.horizon_months,g.conditional_lo,g.conditional_hi,color=COLORS[i],alpha=.1)
        ax.set(title=k,xlabel='Months after data cutoff',xticks=[0,12,24],ylim=(0,100));ax.grid(alpha=.15)
    axes[0].set_ylabel('Scenario upper-envelope score');axes[1].legend(fontsize=7,loc='lower right')
    fig.suptitle('6. Scenario forecasts, conditional cluster-bootstrap intervals',fontweight='bold');fig.tight_layout();save('06_frontier_scenarios')
    br=pd.read_csv(DATA/'C_efficiency_evolution/loss_benchmark_bridge_expanded.csv');mod=json.loads((OUT/'q4_bridge_models.json').read_text(encoding='utf-8'))
    from scipy.special import expit
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,k in zip(axes,['high','medium']):
        g=br[br.Loss_Comparability.str.lower().str.startswith(k)];ax.scatter(g.Val_Loss,g.LB_Average,s=24,color=COLORS[0]);t=mod[k];x=np.linspace(g.Val_Loss.min(),g.Val_Loss.max(),100);ax.plot(x,100*expit(t['intercept']-t['slope']*x),color=COLORS[1]);ax.set(title=f'{k} comparability (n={len(g)})',xlabel='Validation loss',ylabel='Benchmark average')
    fig.suptitle('7. Loss-to-benchmark bridge must be stratified',fontweight='bold');fig.tight_layout();save('07_bridge_strata')
    d=pd.read_csv(OUT/'q4_C8_bbh_tasks.csv').head(10);fig,ax=plt.subplots(figsize=(9,4.8));labels=d.task.str.replace('leaderboard_bbh_','',regex=False)
    ax.barh(labels,d['mean']*100,color=COLORS[0]);ax.invert_yaxis();ax.set(xlabel='Mean raw accuracy across models (%)',title='8. C8 BBH: ten lowest-scoring leaf tasks');fig.tight_layout();save('08_bbh_tasks')
    print('Created 8 figures in PNG and SVG.')

if __name__=='__main__':main()
