"""Finite-layer controls, canonical BREC fitting; all requested outcomes retained."""
import json,os,signal,subprocess,sys,time
from pathlib import Path
ROOT=Path('/root/autodl-tmp/ilg-validation-20260908')
OUT=ROOT/'results/autodl/depth1-layer-controls-v1';OUT.mkdir(parents=True,exist_ok=True)
ENV=dict(os.environ,PATH='/root/miniconda3/bin:'+os.environ.get('PATH',''),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
START=time.time();JOBS=[]
PLAN=[(i,l,m) for i in [298,282,275,280] for l in [4,5] for m in ['ppgnpp','g2n2']]
def save():
 d={'schema':'ilg-depth1-layer-controls-v1','source_commit':'539eba60c9025a181974edbca7f94d09e4a13ca7','started_unix':START,'planned_cells':len(PLAN),'schedule':PLAN,'scope':'four exact finite-round obstructions; canonical BREC training schedule; no full benchmark score','jobs':JOBS}
 t=OUT/'jobs.tmp';t.write_text(json.dumps(d,indent=2)+'\n');t.replace(OUT/'jobs.json')
save()
prior=ROOT/'results/autodl/depth1-verification-v1/jobs.json'
while any(r['status']=='running' for r in json.loads(prior.read_text())['jobs']):
 if time.time()-START>1800:raise SystemExit('prior GPU job did not finish')
 time.sleep(5)
for pair,layers,model in PLAN:
 name=f'{model}-p{pair}-r1-L{layers}'
 cmd=[sys.executable,'-m','experiments.neural.train_brec','--output-dir',str(OUT/f'L{layers}'),'--cache-dir',str(ROOT/'.cache/autodl-depth1-dense'),'--pair-indices',str(pair),'--depths','1','--backbones',model,'--seeds','100','--device','cuda','--backend','dense','--hidden-dim','32','--layers',str(layers)]
 row={'name':name,'pair_index':pair,'layers':layers,'backbone':model,'command':cmd,'started_unix':time.time(),'timeout_seconds':1800,'status':'running'};JOBS.append(row);save();print('START',name,flush=True)
 with (OUT/(name+'.log')).open('w') as f:
  child=subprocess.Popen(cmd,cwd=ROOT,env=ENV,stdout=f,stderr=subprocess.STDOUT,start_new_session=True);row['pid']=child.pid;save()
  try:
   code=child.wait(timeout=1800);row.update(exit_code=code,status='completed' if code==0 else 'failed_or_resource_limited')
  except subprocess.TimeoutExpired:
   os.killpg(child.pid,signal.SIGTERM)
   try:child.wait(timeout=10)
   except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
   row.update(exit_code=child.returncode,status='timeout')
 row['elapsed_seconds']=time.time()-row['started_unix'];save();print('END',name,row['status'],round(row['elapsed_seconds'],2),flush=True)
print('CONTROLS FINISHED',flush=True)
