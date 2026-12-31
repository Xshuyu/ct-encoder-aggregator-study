"""Derive the frozen downstream patient split for isolated SimCLR pretraining.

All identifiers and paths remain in process memory; JSON contains counts and hashes only.
"""
import hashlib
import json
from collections import Counter
from pathlib import Path

from ka_fusion_mil.data.ct_rate_cross_task import load_ct_rate_runtime_entries, patient_key_from_volume_name
from ka_fusion_mil.data.ct_rate_coverage_subset import split_training_for_selection

BASE=Path('/path/to/local-study-data/public_data')
OUT=Path(__file__).resolve().parent

def derive():
    rows,audit=load_ct_rate_runtime_entries(
        repository_metadata=BASE/'radgenome_chestct_manifest/repository_api_9f7043ea.json',
        cache_root=BASE/'radgenome_chestct_cache_v29',
        training_labels_csv=BASE/'ct_rate_labels/train_predicted_labels.csv',
        validation_labels_csv=BASE/'ct_rate_labels/valid_predicted_labels.csv')
    fit_names,selection_names=split_training_for_selection(tuple(sorted(x.volume_name for x in rows if x.partition=='training')))
    fit_names=set(fit_names);selection_names=set(selection_names)
    groups={'fit':[],'selection':[],'test':[],'official':[]}
    for row in rows:
        group=('fit' if row.volume_name in fit_names else 'selection') if row.partition=='training' else ('test' if row.partition=='development' else 'official')
        groups[group].append(row)
    patients={g:{patient_key_from_volume_name(x.volume_name) for x in rr} for g,rr in groups.items()}
    for g in groups:
        assert len({x.volume_name for x in groups[g]})==len(groups[g])
        assert all(x.cache_path.is_file() for x in groups[g])
    assert all(not (patients[a]&patients[b]) for i,a in enumerate(groups) for b in list(groups)[i+1:])
    assert {k:len(v) for k,v in groups.items()}=={'fit':16917,'selection':2985,'test':2216,'official':1441}
    assert {k:len(v) for k,v in patients.items()}=={'fit':14113,'selection':2476,'test':1843,'official':1202}
    digest=lambda xs:hashlib.sha256(('\n'.join(sorted(xs))+'\n').encode()).hexdigest()
    summary={'status':'passed','contains_identifiers':False,'source_intake_sha256':hashlib.sha256(json.dumps(audit,sort_keys=True).encode()).hexdigest(),
             'groups':{g:{'examinations':len(rr),'patients':len(patients[g]),'volume_set_sha256':digest(x.volume_name for x in rr),
                          'patient_set_sha256':digest(patients[g])} for g,rr in groups.items()},
             'all_pairwise_patient_disjoint':True,'test_and_official_excluded_from_fit_and_selection':True,
             'initial_weights':'torchvision ResNet50_Weights.IMAGENET1K_V1; local cached file'}
    return groups,summary

if __name__=='__main__':
    _,summary=derive()
    (OUT/'CLEAN_SPLIT_PREFLIGHT.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    print(json.dumps(summary,indent=2))
