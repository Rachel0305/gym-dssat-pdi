"""Resume only missing frozen 072 jobs; preserve failed and completed evidence."""
import json
import diagnose_five_site_actor_critic_072 as task

def main():
 out=task.OUT
 protected=json.loads((out/'protected_before.json').read_text())
 assert all(task.sha(task.ROOT/p)==h for p,h in protected.items()),'Frozen inputs changed'
 assert (out/'offline_gate.json').exists()
 completed=0
 for site in task.SITES:
  for arm,rep in [('baseline',0)]+[(a,r) for r in range(3) for a in ('original','alternative')]:
   tag=f'{site}_{arm}_{rep}';folder=out/tag
   if (folder/'technical_gate.json').exists() and (folder/'result.json').exists():
    assert json.loads((folder/'technical_gate.json').read_text())['passed']
   else:
    assert not folder.exists() and not (out/f'{tag}.log').exists(),('partial_job_requires_review',tag)
    task.launch(['--worker',site,arm,str(rep)],tag)
   completed+=1
   task.dump(out/'resume_progress.json',dict(completed_runs=completed,maximum_runs=35))
   print(tag,completed,flush=True)
 task.summarize()

if __name__=='__main__':main()
