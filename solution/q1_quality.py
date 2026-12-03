"""Full A1/A2/A3 stream, frozen calibration, conflict-aware quality scoring."""
import json, lzma, hashlib
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import spearmanr
from common import DATA, OUT, SEED, save_json, csv

GROUPS = {
 'education': ['fineweb_edu','modernbert_reasoning','modernbert_professionalism','qurater'],
 'language': ['fluency_en','modernbert_readability'],
 'cleanliness': ['ad_en','modernbert_cleanliness','rps_doc_frac_chars_top_2gram','rps_doc_frac_chars_top_3gram','rps_doc_frac_no_alph_words'],
 'reference': ['dsir_books','dsir_wiki','dsir_math'],
 'structure': ['rps_doc_word_count','rps_doc_num_sentences','rps_doc_unigram_entropy','rps_doc_frac_unique_words','rps_lines_ending_with_terminal_punctution_mark','rps_doc_mean_word_length','rps_lines_numerical_chars_fraction','rps_lines_uppercase_letter_fraction']}
FIELDS=sum(GROUPS.values(),[])
RAWFIELDS=[f for f in FIELDS if f!='qurater']+['qurater_'+str(i) for i in range(4)]
NEG={'rps_doc_frac_chars_top_2gram','rps_doc_frac_chars_top_3gram','rps_doc_frac_no_alph_words'}
TARGET={'rps_doc_mean_word_length','rps_lines_numerical_chars_fraction','rps_lines_uppercase_letter_fraction'}

def vector(x, size):
    if not isinstance(x,list) or len(x)!=size or any(isinstance(v,bool) or not isinstance(v,(int,float)) for v in x):
        return np.full(size,np.nan)
    a=np.asarray(x,float)
    return a if np.isfinite(a).all() else np.full(size,np.nan)

def convert(r):
    v={}
    for f in FIELDS:
        x=r.get(f)
        if f=='fineweb_edu': v[f]=vector(x,1)[0]
        elif f=='qurater':
            for i,a in enumerate(vector(x,4)): v[f+'_'+str(i)]=a
        elif f.startswith('modernbert_'): v[f]=float(softmax(vector(x,6)) @ (np.arange(6)/5))
        elif f in ['ad_en','fluency_en']: v[f]=float(softmax(vector(x,2))[1])
        else: v[f]=float(x) if isinstance(x,(int,float)) and not isinstance(x,bool) and np.isfinite(x) else np.nan
    return [v[f] for f in RAWFIELDS]

def main():
    base=DATA/'A_data_value'
    files=[('A1',base/'slimpajama_quality_signal_sample.jsonl.xz')]+[(('A2' if f.name.startswith('arxiv') else 'A3'),f) for f in sorted((base/'slimpajama_quality_extended').glob('*.xz'))]
    vals=[]; meta=[]; seen={}; examples={}; audits=[]; duplicate_conflict=set(); raw_hashes=[]
    for source,path in files:
        n=bad=invalid=duplicates=0
        with lzma.open(path,'rt',encoding='utf-8') as stream:
            for line_no,line in enumerate(stream,1):
                try: r=json.loads(line)
                except (ValueError,UnicodeError): bad+=1;continue
                n+=1
                domain=r.get('_source_domain') or path.name.split('_')[0]
                ident=str(r.get('id',f'{source}:{line_no}'));key=(domain,ident)
                arr=np.asarray(convert(r)); invalid+=int(not np.isfinite(arr).all())
                raw_hash=hashlib.sha256(json.dumps({f:r.get(f) for f in FIELDS},sort_keys=True,separators=(',',':')).encode()).digest()
                if key in seen:
                    duplicates+=1;ix=seen[key]
                    if raw_hash!=raw_hashes[ix] or not np.array_equal(arr,vals[ix],equal_nan=True): duplicate_conflict.add(ix)
                    meta[ix][source]=True
                else:
                    ix=len(vals);seen[key]=ix;vals.append(arr);raw_hashes.append(raw_hash)
                    meta.append(dict(domain=domain,id=ident,A1=source=='A1',A2=source=='A2',A3=source=='A3'))
                if source=='A1':
                    text=r.get('content','')
                    examples[ix]=dict(text_excerpt=text[:1500],text_chars=len(text),
                       raw_line_duplicate_rate=1-len(set(text.splitlines()))/max(1,len(text.splitlines())),
                       text_sha256=hashlib.sha256(text.encode()).hexdigest())
        audits.append(dict(source=source,file=path.name,records=n,bad_json=bad,invalid=invalid,duplicates=duplicates))
        print('Read',source,n,'records',flush=True)
    x=np.asarray(vals);m=pd.DataFrame(meta)
    good=np.isfinite(x).all(axis=1)
    if duplicate_conflict: good[list(duplicate_conflict)]=False
    rng=np.random.default_rng(SEED)
    domains=sorted(m.domain.unique())
    candidates=[np.flatnonzero(good & m.A1.values & (m.domain.values==d)) for d in domains]
    k=min(2000,min(map(len,candidates)))
    cal=np.concatenate([rng.choice(a,k,replace=False) for a in candidates])
    xt=x.copy()
    # Raw DSIR magnitude is strongly document-length dependent in this package.
    # Use per-word signal as an explicit length-control hypothesis. This is not
    # claimed to be an exact per-token log importance ratio. Keep raw alternative.
    xt_raw=x.copy()
    words=np.maximum(x[:,RAWFIELDS.index('rps_doc_word_count')],1.)
    for f in ['dsir_books','dsir_wiki','dsir_math']:
        j=RAWFIELDS.index(f);xt[:,j]=xt[:,j]/words
    for f in ['rps_doc_word_count','rps_doc_num_sentences']:
        j=RAWFIELDS.index(f);xt[:,j]=np.log1p(np.maximum(xt[:,j],0))
    quant=np.nanquantile(xt[cal],[.01,.25,.75,.99],axis=0)
    zraw=np.clip((xt-quant[0])/np.maximum(quant[3]-quant[0],1e-10),0,1)
    for f in NEG: zraw[:,RAWFIELDS.index(f)]=1-zraw[:,RAWFIELDS.index(f)]
    for f in TARGET:
        j=RAWFIELDS.index(f);l,a,b,h=quant[:,j]
        zraw[:,j]=np.clip(np.minimum((xt[:,j]-l)/max(a-l,1e-10),(h-xt[:,j])/max(h-b,1e-10)),0,1)
    z=np.column_stack([zraw[:,RAWFIELDS.index(f)] if f!='qurater' else np.mean(zraw[:,-4:],axis=1) for f in FIELDS])
    corr=np.corrcoef(z[cal],rowvar=False);sd=np.std(z[cal],axis=0,ddof=1)
    active=sd>1e-10
    critic=sd*np.sum(1-np.nan_to_num(corr),axis=1);critic[~active]=0
    ew=active/active.sum();ge=np.zeros(22);gc=np.zeros(22)
    for fs in GROUPS.values():
        ids=[FIELDS.index(f) for f in fs if active[FIELDS.index(f)]]
        ge[ids]=.2/len(ids);gc[ids]=.2*critic[ids]/critic[ids].sum()
    weights=.7*ge+.3*gc
    prob=np.maximum(z[cal],0)/np.maximum(z[cal].sum(axis=0),1e-15)
    ent=1+np.sum(prob*np.log(np.maximum(prob,1e-15)),axis=0)/np.log(len(cal));ent[~active]=0;ent/=ent.sum()
    arithmetic=z@weights
    group_scores=np.column_stack([z[:,[FIELDS.index(f) for f in fs]]@(weights[[FIELDS.index(f) for f in fs]]/.2) for fs in GROUPS.values()])
    # Arithmetic/harmonic blend is monotone in every oriented component.
    harmonic=1/(np.mean(1/(group_scores+1e-3),axis=1))-1e-3
    final=.7*arithmetic+.3*harmonic
    z_original=z.copy()
    dsir_length=[]
    for f in ['dsir_books','dsir_wiki','dsir_math']:
        j=RAWFIELDS.index(f);fj=FIELDS.index(f)
        l,h=np.quantile(xt_raw[cal,j],[.01,.99])
        z_original[:,fj]=np.clip((xt_raw[:,j]-l)/max(h-l,1e-10),0,1)
        dsir_length.append(dict(indicator=f,raw_vs_words=spearmanr(xt_raw[good&m.A1.values,j],words[good&m.A1.values]).statistic,per_word_vs_words=spearmanr(xt[good&m.A1.values,j],words[good&m.A1.values]).statistic))
    original_group=np.column_stack([z_original[:,[FIELDS.index(f) for f in fs]]@(weights[[FIELDS.index(f) for f in fs]]/.2) for fs in GROUPS.values()])
    original_q=.7*(z_original@weights)+.3*(1/np.mean(1/(original_group+1e-3),axis=1)-1e-3)
    csv('q1_dsir_length_diagnostics.csv',dsir_length)
    conflict=np.ptp(group_scores,axis=1)>.5
    ed_clean=(group_scores[:,0]>.7)&(group_scores[:,2]<.3)
    score=m.copy();score['valid']=good
    score['Q_arithmetic']=np.where(good,arithmetic,np.nan);score['Q']=np.where(good,final,np.nan)
    score['conflict']=np.where(good,conflict,np.nan)
    for j,g in enumerate(GROUPS):score[g]=np.where(good,group_scores[:,j],np.nan)
    score.to_csv(OUT/'q1_sample_scores.csv.gz',index=False,compression='gzip')
    rows=[]
    for scope,mask in [('A1',m.A1.values),('extension',(m.A2|m.A3).values),('union',np.ones(len(m),bool))]:
        for domain in domains:
            allmask=mask&(m.domain.values==domain);sel=allmask&good;n=int(sel.sum())
            if not n:continue
            q=final[sel];se=q.std(ddof=1)/np.sqrt(n)
            rows.append(dict(scope=scope,domain=domain,records=int(allmask.sum()),scored=n,Q=q.mean(),Q_arithmetic=arithmetic[sel].mean(),Q_raw_dsir_same_weights=original_q[sel].mean(),conditional_lo=q.mean()-1.96*se,conditional_hi=q.mean()+1.96*se,conflict_rate=conflict[sel].mean(),education_cleanliness_conflict_rate=ed_clean[sel].mean()))
    summary=csv('q1_domain_quality.csv',rows)
    csv('q1_indicator_weights.csv',pd.DataFrame(dict(indicator=FIELDS,group=[g for g,fs in GROUPS.items() for f in fs],primary=weights,group_equal=ge,group_critic=gc,equal=ew,entropy=ent)))
    csv('q1_ingest_audit.csv',audits)
    save_json('q1_frozen_normalization.json',dict(raw_fields=RAWFIELDS,quantiles=quant,calibration_per_domain=k,seed=SEED,negative=list(NEG),target=list(TARGET)))
    base_ranks=summary.query("scope=='union'").set_index('domain').Q
    sensitivity=[]
    for name,w in [('equal',ew),('entropy',ent),('group_equal',ge),('group_critic',gc),('primary_arithmetic',weights)]:
        s=z@w;means=[s[good&(m.domain.values==d)].mean() for d in domains]
        sensitivity.append(dict(method=name,spearman_vs_final=spearmanr(base_ranks.loc[domains],means).statistic))
    # Reference signals may proxy length; report dropping them instead of hiding this uncertainty.
    for g,fs in GROUPS.items():
        w=weights.copy();w[[FIELDS.index(f) for f in fs]]=0;w/=w.sum();s=z@w
        means=[s[good&(m.domain.values==d)].mean() for d in domains]
        sensitivity.append(dict(method='drop_'+g,spearman_vs_final=spearmanr(base_ranks.loc[domains],means).statistic))
    csv('q1_weight_sensitivity.csv',sensitivity)
    pairs=[]
    for scope,mask in [('A1',m.A1.values),('extension',(m.A2|m.A3).values)]:
        for i in range(5):
            for j in range(i+1,5):
                sel=good&mask
                pairs.append(dict(scope=scope,left=list(GROUPS)[i],right=list(GROUPS)[j],disagreement_rate=np.mean(abs(group_scores[sel,i]-group_scores[sel,j])>.5)))
    csv('q1_conflict_pairs.csv',pairs)
    selected=[]
    for domain in domains:
        ids=np.flatnonzero(good&m.A1.values&(m.domain.values==domain))
        for label,ix in [('low',ids[np.argmin(final[ids])]),('high',ids[np.argmax(final[ids])]),('conflict',ids[np.argmax(np.ptp(group_scores[ids],axis=1))])]:
            selected.append(dict(domain=domain,id=m.iloc[ix].id,selection=label,Q=final[ix],groups=dict(zip(GROUPS,group_scores[ix])),**examples[ix]))
    save_json('q1_text_audit_examples.json',selected)
    raw_diag=[]
    for domain in domains:
        ids=np.flatnonzero(good&m.A1.values&(m.domain.values==domain))
        rates=[examples[ix]['raw_line_duplicate_rate'] for ix in ids]
        raw_diag.append(dict(domain=domain,n=len(ids),Q_vs_duplicate_lines=spearmanr(final[ids],rates).statistic,Q_vs_text_chars=spearmanr(final[ids],[examples[ix]['text_chars'] for ix in ids]).statistic))
    csv('q1_raw_text_diagnostics.csv',raw_diag)
    save_json('q1_summary.json',dict(raw_records=sum(a['records'] for a in audits),unique_records=len(m),invalid_unique=int((~good).sum()),duplicate_conflict_keys=len(duplicate_conflict),calibration_size=len(cal),Q0_domain_equal=float(base_ranks.mean()),note='Q is an operational index, not a calibrated probability or proven token efficiency.'))
    conflict_sensitivity()

def conflict_sensitivity():
    s=pd.read_csv(OUT/'q1_sample_scores.csv.gz')
    spread=s[list(GROUPS)].max(axis=1)-s[list(GROUPS)].min(axis=1)
    rows=[]
    for scope,mask in [('A1',s.A1),('extension',s.A2|s.A3)]:
        for domain in sorted(s.domain.unique()):
            sel=mask&s.valid&s.domain.eq(domain)
            if not sel.any():continue
            for threshold in [.4,.5,.6]:
                rows.append(dict(scope=scope,domain=domain,threshold=threshold,conflict_rate=float((spread[sel]>threshold).mean())))
    csv('q1_conflict_threshold_sensitivity.csv',rows)

if __name__=='__main__':main()
