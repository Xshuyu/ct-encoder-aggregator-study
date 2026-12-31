"""Patient-isolated SimCLR-CT pretraining using the frozen original engine primitives."""
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ka_fusion_mil.training import public_representation_v1_formal as original
from ka_fusion_mil.models.public_representation_v1 import SimCLRRepresentationV1, state_dict_sha256
from ka_fusion_mil.utils import set_seed
from preflight import derive

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'encoder_run'
MAX_GPU_SECONDS=8*3600
MAX_BYTES=25_000_000_000

def hashfile(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()

def save(name,obj):
    p=OUT/name;tmp=p.with_name('.'+p.name+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n');os.replace(tmp,p)

def size():
    return sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())

def main():
    assert not OUT.exists(), 'new output directory required'
    groups,split=derive()
    assert split['status']=='passed' and split['all_pairwise_patient_disjoint']
    assert torch.cuda.is_available()
    OUT.mkdir()
    paths={g:[x.cache_path for x in groups[g]] for g in ('fit','selection')}
    cfg={'status':'running','protocol':'SimCLR-CT-Clean','source_engine_sha256':hashfile(original.__file__),
         'clean_driver_sha256':hashfile(__file__),'split_audit_sha256':hashlib.sha256(json.dumps(split,sort_keys=True).encode()).hexdigest(),
         'fit_examinations':len(paths['fit']),'selection_examinations':len(paths['selection']),
         'test_patients_in_fit_or_selection':0,'official_patients_in_fit_or_selection':0,
         'seed':original.SEED,'architecture':'ResNet-50 ImageNet-1k V1','objective':'symmetric NT-Xent',
         'temperature':original.TEMPERATURE,'three_window_input':True,'batch_size':original.BATCH_SIZE,
         'max_epochs':original.MAXIMUM_EPOCHS,'patience':original.PATIENCE,'gpu_seconds_hard_cap':MAX_GPU_SECONDS,
         'output_bytes_hard_cap':MAX_BYTES,'contains_identifiers':False}
    save('RUN_STARTED.json',cfg)
    set_seed(original.SEED);random.seed(original.SEED);np.random.seed(original.SEED)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    fit=original.DeterministicVolumeSliceDataset(paths['fit'])
    val=original.DeterministicVolumeSliceDataset(paths['selection'])
    opts=dict(batch_size=original.BATCH_SIZE,num_workers=4,pin_memory=True,persistent_workers=False)
    fit_loader=DataLoader(fit,shuffle=True,generator=torch.Generator().manual_seed(original.SEED+300_000),**opts)
    val_loader=DataLoader(val,shuffle=False,**opts)
    device=torch.device('cuda:0');model=SimCLRRepresentationV1(imagenet_weights=True).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=original.BASE_LEARNING_RATE,
                               weight_decay=original.WEIGHT_DECAY,betas=(.9,.999),eps=1e-8)
    scaler=torch.amp.GradScaler('cuda',enabled=True)
    torch.cuda.reset_peak_memory_stats(device)
    started=time.perf_counter();best=math.inf;best_epoch=0;stale=0;skipped=0
    for epoch in range(1,original.MAXIMUM_EPOCHS+1):
        assert time.perf_counter()-started < MAX_GPU_SECONDS, 'GPU time limit'
        assert size()<MAX_BYTES, 'output size limit'
        lr=original.learning_rate_for_epoch(epoch)
        for group in optimizer.param_groups:group['lr']=lr
        fit.set_epoch(epoch);val.set_epoch(epoch)
        train_loss,nskip=original._mean_epoch_loss(model=model,loader=fit_loader,device=device,
                                                   epoch=epoch,optimizer=optimizer,scaler=scaler)
        val_loss,_=original._mean_epoch_loss(model=model,loader=val_loader,device=device,
                                             epoch=epoch,optimizer=None,scaler=None)
        skipped+=nskip
        if val_loss<best:
            best=val_loss;best_epoch=epoch;stale=0
            temp=OUT/'.encoder_best.tmp.pt';torch.save(original._encoder_state_cpu(model),temp)
            os.replace(temp,OUT/'encoder_best.pt')
        else:stale+=1
        row={'epoch':epoch,'train_nt_xent':train_loss,'selection_nt_xent':val_loss,
             'best_epoch':best_epoch,'best_selection_nt_xent':best,'stale_epochs':stale,
             'lr':lr,'skipped_optimizer_steps_cumulative':skipped,
             'elapsed_gpu_wall_seconds':time.perf_counter()-started,
             'peak_allocated_cuda_bytes':torch.cuda.max_memory_allocated(device)}
        save('PROGRESS.json',row)
        with (OUT/'EPOCHS.jsonl').open('a') as f:f.write(json.dumps(row,sort_keys=True)+'\n')
        print(json.dumps(row,sort_keys=True),flush=True)
        if stale>=original.PATIENCE:break
    torch.cuda.synchronize(device)
    weights=torch.load(OUT/'encoder_best.pt',map_location='cpu',weights_only=True)
    done={**cfg,'status':'completed','epochs_completed':epoch,'checkpoint_epoch':best_epoch,
          'selection_mean_nt_xent':best,'encoder_state_dict_sha256':state_dict_sha256(weights),
          'encoder_file_sha256':hashfile(OUT/'encoder_best.pt'),
          'elapsed_gpu_wall_seconds':time.perf_counter()-started,
          'peak_allocated_cuda_bytes':torch.cuda.max_memory_allocated(device),
          'skipped_optimizer_steps_cumulative':skipped,'output_bytes':size()}
    save('COMPLETED.json',done)
    print('COMPLETED',json.dumps({k:done[k] for k in ('checkpoint_epoch','elapsed_gpu_wall_seconds','output_bytes')}),flush=True)

if __name__=='__main__':main()
