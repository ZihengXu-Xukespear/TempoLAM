import argparse,json
from pathlib import Path
from tempolam.tempo import make_schedule
from tempolam.metrics import validate_plan

def main():
    p=argparse.ArgumentParser();p.add_argument("--tasks",required=True,help="JSON list of {task,group,split} from official benchmark registry")
    p.add_argument("--episodes",type=int);p.add_argument("--seed",type=int,default=42);p.add_argument("--output",required=True)
    p.add_argument("--protocol",choices=["custom","robocasa-main","robocasa-tempo"],default="custom")
    p.add_argument("--intervention",choices=["none","observation","speed"],default="none");p.add_argument("--multiplier",type=float)
    p.add_argument("--min-hold",type=int,default=4);p.add_argument("--max-hold",type=int,default=8);p.add_argument("--max-chunks",type=int,default=2000)
    a=p.parse_args();tasks=json.loads(Path(a.tasks).read_text());plan=[]
    if a.episodes is None:a.episodes=50 if a.intervention=="none" else 25
    if a.protocol!="custom" and a.seed!=42:p.error("The paper plans use seed 42")
    if a.intervention!="none" and any(x is None for x in [a.multiplier,a.min_hold,a.max_hold]):p.error("Tempo schedules require a multiplier")
    for j,task in enumerate(tasks):
        for episode in range(a.episodes):
            seed=a.seed+j*a.episodes+episode
            row=dict(task,id=f"{task['task']}/{episode}",episode=episode,seed=seed,policy_seed=seed,protocol=a.protocol,intervention=a.intervention)
            if a.intervention!="none":row["schedule"]=make_schedule(a.max_chunks,a.multiplier,a.min_hold,a.max_hold,seed).tolist()
            plan.append(row)
    validate_plan(plan)
    Path(a.output).write_text(json.dumps(plan,indent=2))
if __name__=="__main__":main()
