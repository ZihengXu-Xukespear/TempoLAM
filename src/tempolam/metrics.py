"""Trajectory-weighted retrieval and task-weighted official outcomes."""
import numpy as np
from collections import Counter, defaultdict


def _group_code(group):
    return {"ATOMICSEEN":"AS","COMPOSITESEEN":"CS","COMPOSITEUNSEEN":"CU"}.get(
        group.upper().replace("-", "").replace("_", "").replace(" ", ""), group.upper())


def validate_plan(plan):
    """Validate a frozen cohort before reporting any paper benchmark aggregate."""
    if not plan or len({r["id"] for r in plan}) != len(plan):
        raise ValueError("Expected nonempty plan with unique episode IDs")
    protocols={r.get("protocol","custom") for r in plan}
    if len(protocols)!=1:
        raise ValueError("Mixed evaluation protocols")
    protocol=protocols.pop()
    if protocol not in ("custom","robocasa-main","robocasa-tempo"):
        raise ValueError("Unknown evaluation protocol")
    tasks=defaultdict(list)
    settings=set()
    for row in plan:
        tasks[row["task"]].append(row)
        intervention=row.get("intervention","none")
        if intervention not in ("none","observation","speed"):
            raise ValueError("Unknown intervention")
        if intervention=="none":
            if row.get("schedule") is not None:
                raise ValueError("Nominal plan cannot include a tempo schedule")
            settings.add((intervention,1.))
            continue
        schedule=np.asarray(row.get("schedule"),dtype=float)
        if (schedule.ndim!=1 or len(schedule)<2 or not np.isfinite(schedule).all()
                or np.min(schedule)<=0 or schedule[0]!=1.):
            raise ValueError("Invalid tempo schedule")
        scales=set(schedule.tolist())-{1.}
        if protocol=="robocasa-tempo":
            permitted={.5,2.} if intervention=="observation" else {.75,1.25}
            if len(scales)!=1 or not scales<=permitted:
                raise ValueError("Unexpected intervention scale for the paper protocol")
            switches=np.flatnonzero(np.diff(schedule))+1
            if np.any(np.diff(np.r_[0,switches])<2):
                raise ValueError("Each completed tempo setting must span multiple chunks")
        settings.update((intervention,s) for s in scales)
    if protocol=="custom":
        return protocol
    if len(settings)!=1:
        raise ValueError("A paper table cell uses one condition")
    intervention=next(iter(settings))[0]
    tempo=protocol=="robocasa-tempo"
    if (intervention!="none")!=tempo:
        raise ValueError("Intervention does not match the named protocol")
    counts=Counter()
    for rows in tasks.values():
        groups={_group_code(r["group"]) for r in rows}
        if len(groups)!=1 or len(rows)!=(25 if tempo else 50) or len({r["seed"] for r in rows})!=len(rows):
            raise ValueError("Unexpected task group, episode count or duplicate initial seed")
        counts[groups.pop()]+=1
    expected={"CS":16} if tempo else {"AS":18,"CS":16,"CU":16}
    if counts!=expected:
        raise ValueError(f"Expected task counts {expected}, received {dict(counts)}")
    return protocol

def recall_at_one(query,gallery,qmeta,gmeta,within_task=False):
    q=np.asarray(query,float);g=np.asarray(gallery,float)
    if q.ndim!=2 or g.ndim!=2 or q.shape[1]!=g.shape[1] or len(q)!=len(qmeta) or len(g)!=len(gmeta):raise ValueError("Invalid embeddings/metadata")
    if not len(q) or not len(g) or not q.shape[1]:
        raise ValueError("Retrieval requires nonempty query and gallery vectors")
    if not np.isfinite(q).all() or not np.isfinite(g).all():
        raise ValueError("Retrieval embeddings must be finite")
    qnorm=np.linalg.norm(q,axis=1,keepdims=True)
    gnorm=np.linalg.norm(g,axis=1,keepdims=True)
    if np.any(qnorm==0) or np.any(gnorm==0) or not np.isfinite(qnorm).all() or not np.isfinite(gnorm).all():
        raise ValueError("Cosine retrieval requires finite nonzero norms")
    if {x["trajectory"] for x in qmeta}&{x["trajectory"] for x in gmeta}:raise ValueError("DEV/TEST trajectories overlap")
    q=q/qnorm;g=g/gnorm
    scores=q@g.T;by={}
    for i,m in enumerate(qmeta):
        allowed=np.array([not within_task or x["task"]==m["task"] for x in gmeta])
        if not allowed.any():raise ValueError("No within-task gallery for query")
        j=int(np.where(allowed,scores[i],-np.inf).argmax())
        hit=(gmeta[j]["semantic"]==m["semantic"] and gmeta[j]["target"]==m["target"])
        by.setdefault(m["trajectory"],[]).append(float(hit))
    return 100*float(np.mean([np.mean(v) for v in by.values()]))

def aggregate(rows):
    tasks={};errors=0
    for row in rows:
        if row.get("error"):errors+=1;continue
        tasks.setdefault(row["task"],[]).append(row)
    group={}
    for task,items in tasks.items():
        task_groups={_group_code(item["group"]) for item in items}
        if len(task_groups)!=1:
            raise ValueError("One task cannot belong to different evaluation groups")
        result=dict(task=task,n=len(items),success_rate=100*np.mean([bool(x["success"]) for x in items]))
        if all("score" in x for x in items):result["score"]=float(np.mean([x["score"] for x in items]))
        group.setdefault(task_groups.pop(),[]).append(result)
    complete=bool(tasks) and errors==0
    return dict(complete=complete,errors=errors,
                protocol_ineligible=sum(bool(r.get("protocol_ineligible")) for r in rows),
                tasks=group,groups={k:float(np.mean([x["success_rate"] for x in v])) for k,v in group.items()} if complete else {},
                overall=float(np.mean([x["success_rate"] for v in group.values() for x in v])) if complete else None)


def aggregate_robodojo(rows, plan):
    """Aggregate per-episode official Score [0,1] and task success on a frozen plan."""
    expected={r["id"]:r for r in plan}
    observed={r["id"]:r for r in rows}
    if (not plan or len(expected)!=len(plan) or len(observed)!=len(rows)
            or expected.keys()!=observed.keys()):
        raise ValueError("Missing, unexpected or duplicate RoboDojo episode IDs")
    tasks=defaultdict(list)
    for episode, planned in expected.items():
        row=observed[episode]
        group=planned["group"]
        if group not in ("Generalize","Precision","Long-Horizon","Open"):
            raise ValueError(f"Unknown RoboDojo group {group}")
        keys=("task","group","scene") if group=="Generalize" else ("task","group")
        if row.get("error") or any(planned[k]!=row[k] for k in keys):
            raise ValueError(f"Official result does not match the frozen plan for {episode}")
        if "seed" in planned and row.get("seed")!=planned["seed"]:
            raise ValueError(f"Initial-state seed differs from the frozen plan for {episode}")
        if type(row["success"]) not in (bool,int) or row["success"] not in (0,1):
            raise ValueError("Official SR must be binary")
        if not np.isfinite(row["score"]) or not 0<=row["score"]<=1:
            raise ValueError("Expected official Score in [0,1]")
        tasks[(group,planned["task"])].append(row)
    result=defaultdict(list)
    for (group,task),items in tasks.items():
        if len(items)!=50:
            raise ValueError(f"Expected 50 episodes for {group}/{task}")
        if group=="Generalize" and Counter(r["scene"] for r in items)!={"standard":25,"randomized":25}:
            raise ValueError(f"Expected 25 standard and 25 randomized scenes for {task}")
        result[group].append({"task":task,"score":100*float(np.mean([r["score"] for r in items])),
                              "sr":100*float(np.mean([r["success"] for r in items]))})
    return {"complete":True,"seeds_verified":all("seed" in item for item in plan),"tasks":dict(result),
            "groups":{group:{metric:float(np.mean([r[metric] for r in items])) for metric in ("score","sr")}
                      for group,items in result.items()}}
