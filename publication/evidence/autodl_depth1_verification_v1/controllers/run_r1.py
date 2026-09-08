"""Fixed depth-one BREC verification; no oracle-dependent filtering."""
import hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
ROOT=Path('/root/autodl-tmp/ilg-validation-20260908')
OUT=ROOT/'results/autodl/depth1-verification-v1'
OUT.mkdir(parents=True,exist_ok=True)
ENV=dict(os.environ,PATH='/root/miniconda3/bin:'+os.environ.get('PATH',''),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
START=time.time();DEADLINE=START+48*3600
LEAD=[118,125,381,390,360,320,380,345]
ORDER=LEAD+[i for i in range(400) if i not in LEAD]
PLAN=[(i,m) for i in ORDER for m in ['ppgnpp','g2n2']]
JOBS=[]
STOP=OUT/'STOP_AFTER_CURRENT_CELL'
def save():
 data={'schema':'ilg-depth1-verification-jobs-v1','source_commit':'539eba60c9025a181974edbca7f94d09e4a13ca7','started_unix':START,'scope':{'pair_indices':list(range(400)),'models':['ppgnpp','g2n2'],'depth':1,'seeds':[100],'hidden_dim':32,'layers':4,'dtype':'float32','backend':'dense','canonical_training_schedule':True},'planned_cells':800,'schedule':PLAN,'maximum_seconds':48*3600,'jobs':JOBS,'stopped':STOP.exists()}
 p=OUT/'jobs.tmp';p.write_text(json.dumps(data,indent=2)+'\n');p.replace(OUT/'jobs.json')
save()
for pair,model in PLAN:
 if STOP.exists() or time.time()>=DEADLINE:break
 name=f'{model}-p{pair:03}-r1-s100'
 cmd=[sys.executable,'-m','experiments.neural.train_brec','--output-dir',str(OUT/'cells'),'--cache-dir',str(ROOT/'.cache/autodl-depth1-dense'),'--pair-indices',str(pair),'--depths','1','--backbones',model,'--seeds','100','--device','cuda','--backend','dense','--hidden-dim','32','--layers','4']
 row={'name':name,'pair_index':pair,'backbone':model,'started_unix':time.time(),'status':'running','timeout_seconds':1800,'command':cmd};JOBS.append(row);save();print('START',name,flush=True)
 with (OUT/(name+'.log')).open('w') as f:
  child=subprocess.Popen(cmd,cwd=ROOT,env=ENV,stdout=f,stderr=subprocess.STDOUT,start_new_session=True);row['pid']=child.pid;save()
  try:
   code=child.wait(timeout=min(1800,max(1,DEADLINE-time.time())));row.update(exit_code=code,status='completed' if code==0 else 'failed_or_resource_limited')
  except subprocess.TimeoutExpired:
   os.killpg(child.pid,signal.SIGTERM)
   try:child.wait(timeout=10)
   except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
   row.update(exit_code=child.returncode,status='timeout')
 row['elapsed_seconds']=time.time()-row['started_unix'];save();print('END',name,row['status'],round(row['elapsed_seconds'],2),flush=True)
save();print('RUN STOPPED' if STOP.exists() else 'RUN FINISHED',len(JOBS),flush=True)
