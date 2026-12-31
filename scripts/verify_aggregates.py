"""Check the released frozen aggregate results without patient data or training."""
import json
from pathlib import Path
P=Path(__file__).resolve().parents[1]
d=json.loads((P/'results/CLEAN_PANEL_RESULTS.json').read_text())
c=d['panels']['Clean']
assert d['resamples']==2000 and d['test_examinations']==2216 and d['patient_clusters']==1843
assert len(c['encoders'])==5 and len(c['aggregators'])==9 and c['seeds']==[7,42,2025]
tau=c['metrics']['auroc']['kendall_tau_b']['median'];gap=c['selection']['auroc']['gap_summary']['auroc']['mean']
assert round(tau['point'],2)==0.53 and round(gap['point'],5)==0.00180
out=P/'generated';out.mkdir(exist_ok=True)
(out/'aggregate_summary.json').write_text(json.dumps({'kendall_tau_b_median':tau,'validation_selected_mean_signed_gap':gap,'resamples':d['resamples'],'note':'Copied existing frozen aggregate summaries; no new inference or bootstrap.'},indent=2)+'\n')
print('PASS: frozen five-encoder / nine-aggregator summaries; no training or patient data used.')
