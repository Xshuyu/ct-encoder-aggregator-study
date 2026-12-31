#!/usr/bin/env python3
"""CPU-only patient-paired CI for validation-selected transfer after full Clean panel.

Uses the original four-encoder draw arrays where available, and re-infers only
additional selected arms. No patient-level predictions or identifiers are saved.
"""
from pathlib import Path
import csv,hashlib,json,time
import numpy as np
import torch
from scipy.stats import rankdata,kendalltau
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader
from ka_fusion_mil.data.ct_rate_cross_task import load_ct_rate_runtime_entries,patient_key_from_volume_name
from ka_fusion_mil.data.ct_rate_coverage_subset import split_training_for_selection
from ka_fusion_mil.training.ct_rate_cross_task import CtRateFeatureBagDataset,_build_model,_prediction_arrays,remap_entries_for_coverage
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'simclr_clean'
PREV=ROOT.parent/'validation_selected'
DATA=Path('/path/to/local-study-data/public_data')
SOURCE=Path('/path/to/local-study-data/outputs')
ORIGINAL={'imagenet_resnet50':SOURCE/'ct_rate_multi_encoder/imagenet_resnet50/main',
          'dinov2_vitb14':SOURCE/'ct_rate_second_encoder',
          'raddino_vitb14':SOURCE/'ct_rate_multi_encoder/raddino_vitb14/main',
          'dinov3_vitl16':SOURCE/'ct_rate_multi_encoder/dinov3_vitl16/main'}
N=2000;SEED=20261225;METRICS=('auroc','ap');SEEDS=(7,42,2025)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def auc(y,p):
 n,k=y.shape;v=[]
 for j in range(k):
  pos=y[:,j].sum()
  if pos==0 or pos==n:continue
  ranks=rankdata(p[:,j]);v.append((ranks[y[:,j]==1].sum()-pos*(pos+1)/2)/(pos*(n-pos)))
 return float(np.mean(v))
def ap(y,p):return float(np.mean([average_precision_score(y[:,j],p[:,j]) for j in range(y.shape[1]) if 0<y[:,j].sum()<len(y)]))
def interval(point,draw):
 lo,hi=np.percentile(draw,[2.5,97.5]);return {'point':float(point),'ci_low':float(lo),'ci_high':float(hi)}
def cache_map():
 result={}
 for path in DATA.iterdir():
  audit=path/'FEATURE_CACHE_AUDIT.json'
  if audit.is_file():result[sha(audit)]=path
 return result
def base_data():
 entries,_=load_ct_rate_runtime_entries(repository_metadata=DATA/'radgenome_chestct_manifest/repository_api_9f7043ea.json',cache_root=DATA/'radgenome_chestct_cache_v29',training_labels_csv=DATA/'ct_rate_labels/train_predicted_labels.csv',validation_labels_csv=DATA/'ct_rate_labels/valid_predicted_labels.csv')
 bypart={}
 for x in entries:bypart.setdefault(x.partition,[]).append(x.volume_name)
 fit,select=split_training_for_selection(tuple(sorted(bypart['training'])))
 remap=remap_entries_for_coverage(entries,fit=set(fit),selection=set(select),evaluation=set(bypart['development']))
 test=[x for x in remap if x.partition=='validation'];assert len(test)==2216
 patients=[patient_key_from_volume_name(x.volume_name) for x in test];_,inv=np.unique(patients,return_inverse=True)
 groups=[np.flatnonzero(inv==i) for i in range(inv.max()+1)];assert len(groups)==1843
 rng=np.random.default_rng(SEED);sample=[np.concatenate([groups[i] for i in rng.integers(0,len(groups),size=len(groups))]) for _ in range(N)]
 return remap,sample

def infer_draws(enc,method,remap,samples,caches):
 preds=[];truth=None;proof=[]
 for seed in SEEDS:
  if enc=='simclr_clean':
   run=(OLD if method in ('triwin_context_mil','bigru') else ROOT)/'downstream'/f'triwindow_{method}_seed{seed}'
  else:run=ORIGINAL[enc]/f'triwindow_{method}_seed{seed}'
  d=json.loads((run/'COMPLETED.json').read_text());checkpoint=run/'best_development_checkpoint.pt'
  assert d['status']=='completed' and sha(checkpoint)==d['checkpoint_sha256']
  if enc=='simclr_clean':
   cache=OLD/'features_triwindow'
   assert sha(cache/'FEATURE_CACHE_AUDIT.json')==d['feature_cache_audit_sha256']
  else:cache=caches[d['feature_cache_audit_sha256']]
  audit=json.loads((cache/'FEATURE_CACHE_AUDIT.json').read_text());dim=int(audit['feature_shape'][1])
  ds=CtRateFeatureBagDataset(remap,partition='validation',feature_root=cache,position_mode='index',selection='full',feature_dim=dim)
  loader=DataLoader(ds,batch_size=4,shuffle=False,num_workers=1)
  model=_build_model(method=method,use_position=True,third_party_root='/path/to/local-resource',feature_dim=dim).to('cpu')
  model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
  y,p=_prediction_arrays(model,loader,torch.device('cpu'))
  if truth is None:truth=y
  else:assert np.array_equal(truth,y)
  assert abs(auc(y,p)-d['validation_metrics']['macro_roc_auc'])<1e-5
  assert abs(ap(y,p)-d['validation_metrics']['macro_average_precision'])<1e-5
  preds.append(p);proof.append({'encoder':enc,'method':method,'seed':seed,'checkpoint_sha256':d['checkpoint_sha256'],'record_sha256':sha(run/'COMPLETED.json')})
  print(json.dumps({'inferred':enc,'method':method,'seed':seed}),flush=True)
 point=np.array([[np.mean([fn(truth,p) for p in preds]) for fn in (auc,ap)]],np.float64)[0]
 draws=np.empty((N,2),np.float32)
 for i,ix in enumerate(samples):
  y=truth[ix]
  draws[i,0]=np.mean([auc(y,p[ix]) for p in preds]);draws[i,1]=np.mean([ap(y,p[ix]) for p in preds])
  if (i+1)%500==0:print(json.dumps({'bootstrap':enc,'method':method,'draws':i+1}),flush=True)
 return point,draws,proof

def main():
 torch.set_num_threads(4);start=time.perf_counter()
 matrix=json.loads((ROOT/'CLEAN_FULL_MATRIX.json').read_text());assert matrix['status']=='complete_from_verified_records'
 encs=matrix['encoders'];choice=matrix['validation_choices']['auroc'];needed=list(matrix['aggregators'])
 remap,samples=base_data();caches=cache_map();draws={};proof=[]
 for enc in encs:
  if enc!='simclr_clean':
   prev=json.loads((PREV/f'BOOTSTRAP_{enc}.json').read_text());arr=np.load(PREV/f'BOOTSTRAP_{enc}.npz')['draws']
   assert prev['bootstrap_seed']==SEED and prev['resamples']==N and arr.shape==(N,4,2)
   for i,method in enumerate(prev['methods']):
    draws[enc,method]=arr[:,i,:]
    for k,metric in enumerate(METRICS):assert abs(prev['points'][method][metric]-matrix['means'][enc][method]['test'][metric])<1e-5
   proof.append({'encoder':enc,'reused_draws':str(PREV/f'BOOTSTRAP_{enc}.npz'),'sha256':sha(PREV/f'BOOTSTRAP_{enc}.npz')})
  for method in needed:
   if (enc,method) in draws:continue
   point,arr,items=infer_draws(enc,method,remap,samples,caches)
   for i,metric in enumerate(METRICS):assert abs(point[i]-matrix['means'][enc][method]['test'][metric])<1e-5
   draws[enc,method]=arr;proof.extend(items)
   np.savez_compressed(ROOT/f'BOOTSTRAP_{enc}_{method}.npz',draws=arr)
 def arm(e,a,m):return draws[e,a][:,METRICS.index(m)]
 def score(e,a,m):return matrix['means'][e][a]['test'][m]
 with (ROOT/'CLEAN_ARM_BOOTSTRAP_SUMMARY.tsv').open('w',newline='') as f:
  w=csv.writer(f,delimiter='\t');w.writerow(('encoder','aggregator','metric','three_seed_test_mean','patient_ci_low','patient_ci_high','resamples','patient_clusters'))
  for e in encs:
   for a in matrix['aggregators']:
    for m in METRICS:
     x=interval(score(e,a,m),arm(e,a,m))
     w.writerow((e,a,m,x['point'],x['ci_low'],x['ci_high'],N,1843))
 strategies={};pairs=[]
 for target in encs:
  strategies[target]={}
  for label,a in [('target_specific',choice['target'][target]),('universal',choice['universal']),('mean_pooling','mean_pooling')]:
   strategies[target][label]={'aggregator':a,**{m:interval(score(target,a,m),arm(target,a,m)) for m in METRICS}}
  for source in encs:
   if source==target:continue
   at=choice['target'][target];au=choice['target'][source]
   r={'source':source,'target':target,'target_aggregator':at,'source_aggregator':au,
      **{m:interval(score(target,at,m)-score(target,au,m),arm(target,at,m)-arm(target,au,m)) for m in METRICS}}
   pairs.append(r)
 summary={}
 for label,allowed in [('all',set(encs)),('no_simclr',set(encs)-{'simclr_clean'})]:
  rr=[r for r in pairs if r['source'] in allowed and r['target'] in allowed];summary[label]={}
  for m in METRICS:
   points=np.array([r[m]['point'] for r in rr]);array=np.stack([arm(r['target'],r['target_aggregator'],m)-arm(r['target'],r['source_aggregator'],m) for r in rr])
   summary[label][m]={'directed_pairs':len(rr),'mean':interval(points.mean(),array.mean(axis=0)),'median':interval(np.median(points),np.median(array,axis=0)),'maximum':interval(points.max(),array.max(axis=0)),'minimum':interval(points.min(),array.min(axis=0)),'negative_point_pairs':int((points<0).sum())}
 # Full panel draws for rank agreement, range contrast, and retrospective regret.
 panel=np.stack([np.stack([draws[e,a] for a in matrix['aggregators']],axis=1) for e in encs],axis=1)
 assert panel.shape==(N,5,9,2)
 np.savez_compressed(ROOT/'FULL_PANEL_BOOTSTRAP_DRAWS.npz',draws=panel)
 points=np.array([[matrix['means'][e][a]['test']['auroc'] for a in matrix['aggregators']] for e in encs])
 def panel_stats(x):
  vals=[kendalltau(x[i],x[j]).statistic for i in range(len(x)) for j in range(i+1,len(x))]
  best=np.argmax(x,axis=1);reg=[x[t].max()-x[t,best[source]] for source in range(len(x)) for t in range(len(x)) if source!=t]
  return np.median(vals),float(np.ptp(x,axis=0).min()-np.ptp(x,axis=1).max()),float(np.mean(reg)),float(np.median(reg)),float(np.max(reg))
 fullpoint=panel_stats(points);fullboot=np.array([panel_stats(panel[i,:,:,0]) for i in range(N)])
 nopoint=panel_stats(points[[0,2,3,4]]);noboot=np.array([panel_stats(panel[i,[0,2,3,4],:,0]) for i in range(N)])
 keys=('median_kendall_tau','range_minus_span','oracle_regret_mean','oracle_regret_median','oracle_regret_max')
 panel_summary={'all':{k:interval(fullpoint[j],fullboot[:,j]) for j,k in enumerate(keys)},'no_simclr':{k:interval(nopoint[j],noboot[:,j]) for j,k in enumerate(keys)},'resamples':N,'bootstrap_seed':SEED,'patients':1843,'condition':'fixed encoders, models, seeds and validation choices; patient-cluster resampling only'}
 (ROOT/'PANEL_BOOTSTRAP_SUMMARY.json').write_text(json.dumps(panel_summary,indent=2,sort_keys=True)+'\n')
 out={'status':'completed','selection_metric' :'internal_validation_auroc','bootstrap_seed':SEED,'resamples':N,'patients':1843,'test_examinations':2216,'selection_choices':choice,'needed_methods':needed,'strategies':strategies,'directed_pairs':pairs,'summaries':summary,'proof':proof,'elapsed_cpu_seconds':time.perf_counter()-start,'contains_identifiers':False,'predictions_exported':False}
 (ROOT/'CLEAN_TRANSFER_BOOTSTRAP.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
 print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
