#!/usr/bin/env python3
"""Analyze full 5x9 tri-window panel only after 21/21 Clean completions are verified."""
from pathlib import Path
import csv,hashlib,json,statistics
import numpy as np
from scipy.stats import kendalltau
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'simclr_clean'
SOURCE=Path('/path/to/local-study-data/outputs')
ENC={'imagenet_resnet50':SOURCE/'ct_rate_multi_encoder/imagenet_resnet50/main',
     'simclr_clean':None,
     'dinov2_vitb14':SOURCE/'ct_rate_second_encoder',
     'raddino_vitb14':SOURCE/'ct_rate_multi_encoder/raddino_vitb14/main',
     'dinov3_vitl16':SOURCE/'ct_rate_multi_encoder/dinov3_vitl16/main'}
AGG=('mean_pooling','gated_abmil','transmil','dtfd_mil','triwin_context_mil','bilstm','bigru','temporal_cnn','axial_transformer')
SEEDS=(7,42,2025); METRICS={'auroc':'macro_roc_auc','ap':'macro_average_precision'}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def load():
 ledger=json.loads((ROOT/'EXTENSION_LEDGER.json').read_text());assert ledger['status']=='COMPLETED_VERIFIED',ledger['status']
 rows=[];raw={}
 for enc,dirpath in ENC.items():
  for agg in AGG:
   for seed in SEEDS:
    if enc=='simclr_clean':
     run=(OLD if agg in ('triwin_context_mil','bigru') else ROOT)/'downstream'/f'triwindow_{agg}_seed{seed}'
    else:run=dirpath/f'triwindow_{agg}_seed{seed}'
    p=run/'COMPLETED.json';d=json.loads(p.read_text());cp=run/'best_development_checkpoint.pt'
    assert d['status']=='completed' and d['method']==agg and d['seed']==seed and d['input_view']=='triwindow'
    assert d['coverage_subset']['evaluation_volumes']==2216 and not d['official_validation_accessed']
    assert cp.is_file() and sha(cp)==d['checkpoint_sha256']
    metrics={stage:{key:float(d[field][name]) for key,name in METRICS.items()}
             for stage,field in [('validation','best_development_metrics'),('test','validation_metrics')]}
    assert d['best_development_metrics']['sample_count']==2985 and d['validation_metrics']['sample_count']==2216
    raw[enc,agg,seed]=metrics
    rows.append({'encoder':enc,'aggregator':agg,'seed':seed,'record':str(p),'record_sha256':sha(p),'checkpoint':str(cp),'checkpoint_sha256':d['checkpoint_sha256'],
                 'validation_auroc':metrics['validation']['auroc'],'validation_ap':metrics['validation']['ap'],
                 'test_auroc':metrics['test']['auroc'],'test_ap':metrics['test']['ap']})
 return raw,rows
def main():
 raw,rows=load();encs=list(ENC)
 means={e:{a:{stage:{m:statistics.mean(raw[e,a,s][stage][m] for s in SEEDS) for m in METRICS} for stage in ('validation','test')} for a in AGG} for e in encs}
 tau={stage:[[float(kendalltau([means[a][m][stage]['auroc'] for m in AGG],[means[b][m][stage]['auroc'] for m in AGG]).statistic) for b in encs] for a in encs] for stage in ('validation','test')}
 oracle={stage:[[max(means[t][a][stage]['auroc'] for a in AGG)-means[t][max(AGG,key=lambda a:means[s][a][stage]['auroc'])][stage]['auroc'] for t in encs] for s in encs] for stage in ('validation','test')}
 choice={metric:{'target':{e:max(AGG,key=lambda a:means[e][a]['validation'][metric]) for e in encs},
                 'universal':max(AGG,key=lambda a:statistics.mean(means[e][a]['validation'][metric] for e in encs)),
                 'leave_target_out':{t:max(AGG,key=lambda a:statistics.mean(means[e][a]['validation'][metric] for e in encs if e!=t)) for t in encs}} for metric in METRICS}
 pairs=[]
 for sm,c in choice.items():
  for target in encs:
   for source in encs:
    if source==target:continue
    arms={'target_specific':c['target'][target],'cross_encoder':c['target'][source],'universal':c['universal'],'universal_leave_target_out':c['leave_target_out'][target],'mean_pooling':'mean_pooling'}
    row={'selection_metric':sm,'source':source,'target':target,'choices':arms}
    row['test']={metric:{strategy:means[target][agg]['test'][metric] for strategy,agg in arms.items()} for metric in METRICS}
    row['signed_gap']={metric:row['test'][metric]['target_specific']-row['test'][metric]['cross_encoder'] for metric in METRICS}
    pairs.append(row)
 transfer={}
 for sm in METRICS:
  transfer[sm]={}
  for subset,subset_enc in [('all',encs),('no_simclr',[e for e in encs if e!='simclr_clean'])]:
   rr=[r for r in pairs if r['selection_metric']==sm and r['source'] in subset_enc and r['target'] in subset_enc]
   transfer[sm][subset]={metric:{'n_pairs':len(rr),'mean':statistics.mean(r['signed_gap'][metric] for r in rr),'median':statistics.median(r['signed_gap'][metric] for r in rr),'max':max(r['signed_gap'][metric] for r in rr),'min':min(r['signed_gap'][metric] for r in rr),'negative_pairs':sum(r['signed_gap'][metric]<0 for r in rr)} for metric in METRICS}
 out={'status':'complete_from_verified_records','scope':'triwindow; Clean replaces original exposed SimCLR for 9-aggregator matrix','seeds':SEEDS,'encoders':encs,'aggregators':AGG,'means':means,'kendall_tau':tau,'oracle_regret':oracle,'validation_choices':choice,'transfer_pairs':pairs,'transfer_summary':transfer,'source_records':rows,'patient_bootstrap_ci':None}
 (ROOT/'CLEAN_FULL_MATRIX.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
 with (ROOT/'CLEAN_FULL_MATRIX.tsv').open('w',newline='') as f:
  keys=['encoder','aggregator','seed','validation_auroc','validation_ap','test_auroc','test_ap','checkpoint_sha256','checkpoint','record','record_sha256'];w=csv.DictWriter(f,keys,delimiter='\t');w.writeheader();w.writerows([{k:r[k] for k in keys} for r in rows])
 print(json.dumps({'records':len(rows),'clean_best':max(AGG,key=lambda a:means['simclr_clean'][a]['test']['auroc']),'clean_scores':{a:means['simclr_clean'][a]['test'] for a in AGG},'transfer_summary':transfer},indent=2))
if __name__=='__main__':main()
