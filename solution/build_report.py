"""Build the Chinese Markdown report directly from computed CSV/JSON outputs."""
import json,re
import numpy as np
import pandas as pd
from common import ROOT,OUT

def frame(name):return pd.read_csv(OUT/name)
def model(name):return json.loads((OUT/name).read_text(encoding='utf-8'))
def table(df,columns=None,rename=None,digits=4):
    if columns is not None:df=df[columns]
    if rename:df=df.rename(columns=rename)
    def fmt(x):
        if pd.isna(x):return '—'
        if isinstance(x,(bool,np.bool_)):return '是' if x else '否'
        if isinstance(x,(float,np.floating)):
            if abs(x)>=1e8 or (x!=0 and abs(x)<1e-4):return f'{x:.3e}'
            return f'{x:.{digits}f}'
        return str(x).replace('|','/').replace('\n',' ')
    lines=['| '+' | '.join(map(str,df.columns))+' |','| '+' | '.join(['---']*len(df.columns))+' |']
    lines+=['| '+' | '.join(fmt(x) for x in row)+' |' for row in df.itertuples(index=False,name=None)]
    return '\n'.join(lines)

def main():
    q=frame('q1_domain_quality.csv');s=q.query("scope=='A1'").set_index('domain');u=q.query("scope=='union'").set_index('domain')
    quality=pd.DataFrame({'领域':u.index,'A1有效数':s.loc[u.index].scored.values,'联合有效数':u.scored.values,'A1 Q':s.loc[u.index].Q.values,'联合 Q':u.Q.values,'联合冲突率':u.conflict_rate.values})
    q3=frame('q3_optimal_allocations.csv');q3s=model('q3_summary.json');sc=model('q2_model.json')
    costs=q3.query('context==2048').copy();costs['cost']=costs.cost.map({'exponential':'指数','power':'幂函数','logarithmic':'对数'})
    costcols=['C_FLOPs','cost','N_B','D_B','Q','loss','quality_share']
    costnames={'C_FLOPs':'预算 FLOPs','cost':'成本','N_B':'参数 B','D_B':'数据 B token','Q':'Q*','loss':'预测 Loss','quality_share':'质量成本占比'}
    mainopt=costs[costs.cost.eq('指数')]
    mix=frame('q1_mixture_validation.csv')
    params=pd.DataFrame({'参数':['E','a','b','α','β'],'估计':sc['theta'],'条件下限':sc['parameter_ci'][0],'条件上限':sc['parameter_ci'][1]})
    scaling=frame('q2_validation.csv');scaling=scaling[~scaling.dataset.str.startswith('B1_leave_size_')|scaling.dataset.eq('B1_leave_size_all')]
    forecasts=frame('q4_frontier_forecast.csv').query("scenario=='half_historical_growth' and horizon_months>0")
    trend=frame('q4_trend_sensitivity.csv')
    ev=model('q4_summary.json');ec=ev['coef'];eh=ev['temporal_holdout'];sup=ev['C4_supplemental']
    decomp=frame('q4_contribution_decomposition.csv').set_index('kind');post=decomp.loc['posttrained']
    postforecast=forecasts.query("kind=='posttrained'").set_index('horizon_months')
    stopped=trend.query("kind=='posttrained' and technology_trend_retention==0").set_index('horizon_months')
    usage=[
      ['A1','全量质量与原文核验','观测标注','q1_quality.py'],
      ['A2/A3','扩展集全量评分与对照','观测标注','q1_quality.py'],
      ['A4/A5','512组配方训练与内部验证','观测标注','q1_mixture.py'],
      ['A6–A11','1M/60M/1B 独立检验','观测标注','q1_mixture.py'],
      ['A12–A15','10B/70B 外推排序敏感性','估算，配方为子集','q1_mixture.py'],
      ['A16','域映射及未知映射插补','参考','q1_mixture.py'],
      ['B1','主标度律拟合和分组检验','观测标注','q2_scaling.py'],
      ['B2','族外直接迁移检验','半合成','q2_scaling.py'],
      ['B4/B5','跨族、文献验证','来源及验证集混合','q2_scaling.py'],
      ['B6/B7','质量标定、B7新增ID检验','半合成','q2_scaling.py'],
      ['B9/B10','大参数元数据与估算外推','公开元数据/估算','q2_scaling.py'],
      ['C1','六维评分、类型、许可和日期','观测标注','q4_evolution.py'],
      ['C3','重叠、历史范围和可比性审计','混合','q4_evolution.py'],
      ['C4','开放权重、算力、数据量与规模验证','公开元数据','q4_evolution.py'],
      ['C6','分层 Loss–Benchmark 桥接','高可比/中可比','q4_evolution.py'],
      ['C7','上下文实际取值','公开架构元数据','q3_optimize.py'],
      ['C8','全目录逐任务 BBH 聚合','观测标注','q4_evolution.py']]
    usage=pd.DataFrame(usage,columns=['编号','实际用途','证据性质','实现'])
    usage.to_csv(OUT/'data_usage.csv',index=False)
    tokens={
      'MAIN_OPT':table(mainopt,costcols,costnames),
      'DATA_USE':table(usage),
      'QUALITY':table(quality),
      'MIX_VALID':table(mix,['dataset','n','rmse','r2','spearman'],{'dataset':'数据集','n':'配方数','rmse':'综合 RMSE','r2':'综合 R²','spearman':'排序相关'}),
      'RECIPE':table(frame('q1_selected_recipe.csv'),['domain','reference_share','selected_share','mapping_type'],{'domain':'训练域','reference_share':'参考配比','selected_share':'小模型候选配比','mapping_type':'映射类型'}),
      'Q0':f"{q3s['Q0']:.6f}",
      'Q4_N':f"{ev['selected_rows']:,}",
      'Q4_TYPES':f"{ev['counts_by_type']['pretrained']:,} 个 pretrained、{ev['counts_by_type']['posttrained']:,} 个 posttrained",
      'Q4_COEF':f"z={ec['intercept']:.6f}+{ec['log_N']:.6f}\\log n+{ec['time_years']:.6f}t+{ec['posttrained']:.6f}I_{{post}}.",
      'Q4_HOLDOUT':f"后续 {eh['n']} 个模型均分预测 RMSE≈{eh['rmse']:.3f}；残差分位情景上沿覆盖率约 {eh['frontier_coverage']:.2%}",
      'Q4_POST_DECOMP':f"规模构成贡献约 {post.scale_points:+.2f} 分，非规模时间项约 {post.non_scale_time_points:+.2f} 分；占净变化的比例约 {post.scale_share:.2%} 与 {post.non_scale_share:.2%}",
      'Q4_MATCHED_N':str(ev['C4_complete_matched']),
      'Q4_SUPPLEMENTAL':f"样本内 RMSE≈{sup['rmse']:.2f}。其 log 算力、log 数据量、时间系数约为 {sup['coef'][1]:.3f}、{sup['coef'][2]:.3f}、{sup['coef'][3]:.3f}",
      'Q4_CONDITION':f"{sup['condition_number']:.2f}",
      'Q4_POST_FORECAST':f"{postforecast.loc[12,'frontier_p95']:.2f}/{postforecast.loc[24,'frontier_p95']:.2f}",
      'Q4_POST_STOPPED':f"{stopped.loc[12,'frontier_p95']:.2f}/{stopped.loc[24,'frontier_p95']:.2f}",
      'Q4_POST_RANGE':f"{stopped.loc[24,'frontier_p95']:.2f} 到 {postforecast.loc[24,'frontier_p95']:.2f}",
      'PARAMETERS':table(params,digits=6),
      'SCALING_VALID':table(scaling,['dataset','n','rmse','r2'],{'dataset':'检验','n':'样本数','rmse':'RMSE','r2':'R²'},digits=6),
      'QUALITY_VALID':table(frame('q2_quality_validation.csv'),['dataset','n','rmse','r2'],{'dataset':'半合成质量检验','n':'样本数'}),
      'ALL_COSTS':table(costs,costcols,costnames),
      'CONTEXT':table(frame('q3_context_sensitivity.csv'),rename={'context':'上下文','attention_to_training_ratio':'注意力/基础训练','training_budget_fraction_excluding_quality':'不计质量时基础训练份额'}),
      'TRANSITIONS':table(frame('q3_transition_brackets.csv'),rename={'cost':'成本','from_regime':'原状态','to_regime':'新状态','C_lower':'预算下界','C_upper':'预算上界'}),
      'DECOMP':table(frame('q4_contribution_decomposition.csv'),['kind','observed_score_change','scale_points','non_scale_time_points','modeled_change','scale_share','non_scale_share'],{'kind':'类型','observed_score_change':'实际均分变化','scale_points':'规模贡献分','non_scale_time_points':'时间贡献分','modeled_change':'模型净变化','scale_share':'规模占净变化','non_scale_share':'时间占净变化'}),
      'FORECAST':table(forecasts,['kind','horizon_months','forecast_date','frontier_p95','conditional_lo','conditional_hi'],{'kind':'类型','horizon_months':'月数','forecast_date':'目标日','frontier_p95':'情景上沿','conditional_lo':'条件95%下限','conditional_hi':'条件95%上限'}),
      'TREND':table(trend,['kind','horizon_months','technology_trend_retention','frontier_p95'],{'kind':'类型','horizon_months':'月数','technology_trend_retention':'非规模趋势保留比例','frontier_p95':'情景前沿'}),
      'BRIDGE':table(frame('q4_bridge_validation.csv'),['stratum','n','negative_loss_coefficient','r2','rmse','loo_rmse'],{'stratum':'可比层','n':'样本数','negative_loss_coefficient':'负Loss系数','r2':'R²','rmse':'训练RMSE','loo_rmse':'留一RMSE'}),
      'BRIDGE_Q3':table(frame('q4_Q3_bridge_projections.csv'),['C_FLOPs','loss','stratum','mapped_score','outside_bridge_loss_range'],{'C_FLOPs':'预算','loss':'优化Loss','stratum':'桥接层','mapped_score':'映射分数','outside_bridge_loss_range':'超出该层Loss范围'})}
    text=(ROOT/'report_template.md').read_text(encoding='utf-8')
    for key,value in tokens.items():text=text.replace('@@'+key+'@@',value)
    missing=re.findall(r'@@\w+@@',text)
    assert not missing,missing
    (ROOT/'四问分析报告.md').write_text(text,encoding='utf-8')
    print('Created 四问分析报告.md from computed results.')

if __name__=='__main__':main()
