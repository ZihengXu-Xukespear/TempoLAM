"""Sequential causal replay with optimizer-boundary resumable checkpoints."""
from pathlib import Path
import random,json,math,shutil
import numpy as np
import torch
from torch.nn import functional as F
from .runtime import RuntimeState,observe,step
from .data import Episode

LEGACY_EARLY_STOPPING = dict(monitor="val_action_loss", patience=3, min_delta=0.0,
                             validation_every_epochs=1)

def rng_state():return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
def restore_rng(s):
    random.setstate(s["python"]);np.random.set_state(s["numpy"]);torch.set_rng_state(s["torch"].cpu())
    if s["cuda"]:torch.cuda.set_rng_state_all([x.cpu() for x in s["cuda"]])

def replay_window(core,bridge,episode,start,length,statistics,predicted=False,threshold=.5,batch_provider=None):
    """Recompute complete causal prefix; only the requested unroll retains its graph."""
    stop=min(start+length,len(episode.queries))
    if core.variant=="native":
        losses=[]
        for index in episode.queries[start:stop]:
            batch=batch_provider(episode,int(index)) if batch_provider else episode.native_batch(int(index))
            losses.append(bridge.loss(batch))
        if not losses:raise ValueError("Empty training window")
        action=torch.stack(losses).mean()
        return dict(loss=action,action=action,boundary=action*0,effect=action*0,windows=len(losses))
    state=RuntimeState();losses=[];positives=[];negatives=[];effects=[];last=-1
    entry_query=None
    endpoint=None
    ref=episode.tensors["visual"]
    mean=torch.as_tensor(statistics["proprio_mean"],device=ref.device,dtype=ref.dtype)
    std=torch.as_tensor(statistics["proprio_std"],device=ref.device,dtype=ref.dtype)
    scale=torch.as_tensor(statistics["effect_scale"],device=ref.device,dtype=ref.dtype)
    for k,index in enumerate(episode.queries[:stop]):
        active=k>=start
        with torch.set_grad_enabled(active and torch.is_grad_enabled()):
            # The visual stream can be slower than the executed-command stream.
            for j in episode.observed_between(last,index):
                observe(core,state,ref[j],(episode.tensors["proprio"][j]-mean)/std,float(episode.times[j]))
            obs=episode.latest_observation_index(index)
            # Labels use the actual decision index. Encoder inputs and the
            # command prefix still stop at the most recent visual observation.
            previous_endpoint=endpoint
            force=None if predicted else (previous_endpoint is not None and index>=previous_endpoint)
            out,state=step(core,state,ref[obs],(episode.tensors["proprio"][obs]-mean)/std,episode.tensors["language"],
                           float(episode.times[obs]),episode.command_history(obs),threshold,force,
                           decision_time=episode.times[index])
            if out["entry"]:
                entry_query=int(index)
                endpoint=episode.endpoint(episode.times[entry_query])
            if active:
                batch=batch_provider(episode,int(index)) if batch_provider else episode.native_batch(int(index))
                losses.append(bridge.loss(batch,out["event_residual"],out["tempo_residual"]))
                if core.variant in ("full","ece_only"):
                    if previous_endpoint is not None:
                        positive=bool(index>=previous_endpoint)
                        # Balance positives and the one-chunk neighborhood of negatives.
                        near=(previous_endpoint-index)<=int(np.median(np.diff(episode.queries))) if len(episode.queries)>1 else True
                        if positive or near:
                            target=out["logit"].new_tensor(float(positive))
                            (positives if positive else negatives).append(F.binary_cross_entropy_with_logits(out["logit"],target))
                    if endpoint is not None:
                        target=ref[endpoint]-ref[entry_query]
                        effects.append(F.huber_loss(out["effect"]/scale,target/scale,delta=1.))
        last=int(index)
        if not active:state.detach_state()
    if not losses:raise ValueError("Empty training window")
    action=torch.stack(losses).mean();zero=action*0
    auxiliary={name:(torch.stack(items).sum(), len(items)) for name,items in
               (("positive",positives),("negative",negatives),("effect",effects)) if items}
    groups=[auxiliary[name][0]/auxiliary[name][1] for name in ("positive","negative") if name in auxiliary]
    boundary=torch.stack(groups).mean() if groups else zero
    effect=auxiliary["effect"][0]/auxiliary["effect"][1] if effects else zero
    return dict(loss=action+.1*boundary+.1*effect,action=action,boundary=boundary,effect=effect,
                windows=len(losses),auxiliary=auxiliary)


class _BatchLoss:
    """Reduce each objective over its own valid queries without retaining XR-1 graphs."""
    def __init__(self, core, legacy):
        self.core_parameters=[p for p in core.parameters() if p.requires_grad]
        self.legacy=legacy
        self.windows=0
        self.action_sum=0.
        self.counts=dict(positive=0,negative=0,effect=0)
        self.sums=dict.fromkeys(self.counts,0.)
        self.gradients={name:{} for name in self.counts}

    def add(self, result):
        windows=result["windows"]
        action=result["loss"] if self.legacy else result.get("action",result["loss"])
        if not self.legacy:
            for name,(total,count) in result.get("auxiliary",{}).items():
                self.sums[name]+=total.item()
                self.counts[name]+=count
                if not total.requires_grad:
                    continue
                # Only the added core receives auxiliary gradients. The backbone's
                # full gradient is allocated once, by the action backward below.
                grads=torch.autograd.grad(total,self.core_parameters,allow_unused=True,retain_graph=True)
                saved=self.gradients[name]
                for parameter,grad in zip(self.core_parameters,grads):
                    if grad is None:
                        continue
                    if parameter in saved:
                        saved[parameter].add_(grad)
                    else:
                        saved[parameter]=grad.detach().clone()
        (action*windows).backward()
        self.action_sum+=action.item()*windows
        self.windows+=windows

    @torch.no_grad()
    def finish(self, parameters):
        for parameter in parameters:
            if parameter.grad is not None:
                parameter.grad.div_(self.windows)
        loss=self.action_sum/self.windows
        bce_groups=sum(self.counts[name]>0 for name in ("positive","negative"))
        for name,count in self.counts.items():
            if not count:
                continue
            scale=.1/(count*(1 if name=="effect" else bce_groups))
            loss+=scale*self.sums[name]
            for parameter,grad in self.gradients[name].items():
                if parameter.grad is None:
                    parameter.grad=grad.mul(scale)
                else:
                    parameter.grad.add_(grad,alpha=scale)
        return loss

class Trainer:
    def __init__(self,core,bridge,entries,root,statistics,output,seed=42,lr=2e-5,window=16,effective_batch=64,threshold=.5,batch_provider=None,early_stopping=None):
        self.core=core;self.bridge=bridge;self.entries=entries;self.root=root;self.statistics=statistics;self.output=Path(output)
        self.window=window;self.effective_batch=effective_batch;self.threshold=threshold;self.batch_provider=batch_provider
        self.params=[p for p in list(core.parameters())+list(bridge.parameters()) if p.requires_grad]
        if not self.params:raise ValueError("No trainable parameters")
        self.optimizer=torch.optim.AdamW(self.params,lr=lr,weight_decay=.01)
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        self.epoch=0;self.updates=0;self.order=[];self.cursor=0;self.best=float("inf")
        if early_stopping is not None and early_stopping!=LEGACY_EARLY_STOPPING:
            raise ValueError("The optional early-stopping protocol requires val_action_loss, patience=3, min_delta=0, validation every epoch")
        self.early_stopping_config=dict(LEGACY_EARLY_STOPPING,patience=None) if early_stopping is None else early_stopping.copy()
        self.replay_protocol="balanced_trajectories"
        self.loss_reduction="effective_batch"
        self.predicted_entries=set()
        self.bad_validations=0;self.validation_checks=0;self.early_stopped=False
        self.partial_validation_checks=0
        self.best_epoch_validation=float("inf")
        self.output.mkdir(parents=True,exist_ok=True)
        self.identity=dict(entries=entries,window=window,effective_batch=effective_batch,finetune=bridge.finetune)

    def save(self,name):
        state=dict(encoder=type(self.core).__name__,identity=self.identity,core=self.core.state_dict(),config=vars(self.core.config),variant=self.core.variant,
                   optimizer=self.optimizer.state_dict(),rng=rng_state(),epoch=self.epoch,updates=self.updates,
                   order=self.order,cursor=self.cursor,best=self.best,statistics=self.statistics,threshold=self.threshold,
                   replay_protocol=self.replay_protocol,predicted_entries=sorted(self.predicted_entries),
                   loss_reduction=self.loss_reduction,
                   early_stopping=dict(self.early_stopping_config,bad_validations=self.bad_validations,
                                       validation_checks=self.validation_checks,early_stopped=self.early_stopped,
                                       partial_validation_checks=self.partial_validation_checks,
                                       best_epoch_validation=self.best_epoch_validation))
        if self.bridge.finetune:state["backbone"]=self.bridge.model.state_dict()
        target=self.output/name;temporary=target.with_suffix(".tmp")
        torch.save(state,temporary);temporary.replace(target)

    def resume(self,path):
        # Load only a checkpoint you produced/trust: optimizer RNG includes Python objects.
        state=torch.load(path,map_location="cpu",weights_only=False)
        if state.get("encoder", "TempoLAMCore")!=type(self.core).__name__:raise ValueError("Encoder mismatch")
        if state.get("identity")!=self.identity:raise ValueError("Resume data/budget identity mismatch")
        if state["config"]!=vars(self.core.config) or state["variant"]!=self.core.variant:raise ValueError("Checkpoint config mismatch")
        stopping=state.get("early_stopping")
        if stopping is None:
            if state["epoch"]!=0 or state["best"]!=float("inf"):
                raise ValueError("Legacy checkpoint lacks early-stop history; cannot resume without resetting the stopping rule")
            stopping=dict(self.early_stopping_config,bad_validations=0,validation_checks=0,early_stopped=False)
        if any(stopping.get(k)!=v for k,v in self.early_stopping_config.items()):
            raise ValueError("Resume early-stopping protocol mismatch")
        for k in ("bad_validations","validation_checks","early_stopped"):setattr(self,k,stopping[k])
        self.partial_validation_checks=stopping.get("partial_validation_checks",0)
        self.best_epoch_validation=stopping.get("best_epoch_validation",state["best"])
        self.core.load_state_dict(state["core"])
        if "backbone" in state:self.bridge.model.load_state_dict(state["backbone"])
        self.optimizer.load_state_dict(state["optimizer"])
        for k in ("epoch","updates","order","cursor","best","threshold"):setattr(self,k,state[k])
        # Pre-protocol checkpoints drew a Bernoulli value for each window.
        # Preserve that RNG sequence when continuing an existing run.
        self.replay_protocol=state.get("replay_protocol","legacy_bernoulli")
        self.loss_reduction=state.get("loss_reduction","per_unroll")
        if self.loss_reduction not in ("effective_batch","per_unroll"):
            raise ValueError("Unknown checkpoint loss reduction")
        if self.replay_protocol=="balanced_trajectories":
            self.predicted_entries=set(state["predicted_entries"])
        elif self.replay_protocol!="legacy_bernoulli":
            raise ValueError("Unknown checkpoint replay protocol")
        if state["statistics"]!=self.statistics:raise ValueError("Training statistics mismatch")
        # Keep the selected weights available when continuing in a new output directory.
        source_best=Path(path).parent/"best.pt";target_best=self.output/"best.pt"
        if math.isfinite(self.best) and source_best.is_file() and source_best.resolve()!=target_best.resolve():
            selected=torch.load(source_best,map_location="cpu",weights_only=False)
            if selected["best"]!=self.best or selected.get("identity")!=self.identity:
                raise ValueError("Source best checkpoint does not match resumed training")
            temporary=target_best.with_suffix(".tmp");shutil.copyfile(source_best,temporary);temporary.replace(target_best)
        restore_rng(state["rng"])

    def update_validation(self,value,*,completed_epoch=True):
        """Select on all validations; only completed epochs advance legacy patience."""
        if not math.isfinite(value):raise ValueError("Non-finite validation action loss")
        if self.early_stopped:raise RuntimeError("Training has already early-stopped")
        self.validation_checks+=1
        improved=value<self.best
        if improved:self.best=value
        if completed_epoch:
            if value<self.best_epoch_validation:
                self.best_epoch_validation=value
                self.bad_validations=0
            else:
                self.bad_validations+=1
            patience=self.early_stopping_config["patience"]
            self.early_stopped=patience is not None and self.bad_validations>=patience
        else:
            self.partial_validation_checks+=1
        return improved

    def build_order(self):
        items=[]
        trajectories=[]
        for n,e in enumerate(self.entries):
            if e["split"]!="train":continue
            trajectories.append(n)
            ep=Episode(e,self.root)
            for start in range(0,len(ep.queries),self.window):items.append((n,start,min(start+self.window,len(ep.queries))))
        if not items:raise ValueError("Training split with at least one action window required")
        self.predicted_entries=set()
        if self.replay_protocol=="balanced_trajectories" and self.epoch>0:
            # Alternate the extra trajectory on odd cohorts to balance across epochs.
            count=(len(trajectories)+(self.epoch%2))//2
            self.predicted_entries=set(random.sample(trajectories,count))
        random.shuffle(items);self.order=items;self.cursor=0

    @torch.no_grad()
    def validate(self):
        before=rng_state();self.core.eval();torch.manual_seed(42)
        values=[]
        try:
            for e in self.entries:
                if e["split"]!="val":continue
                ep=Episode(e,self.root,self.params[0].device);local=[]
                for start in range(0,len(ep.queries),self.window):
                    r=replay_window(self.core,self.bridge,ep,start,self.window,self.statistics,True,self.threshold,self.batch_provider)
                    local.extend([r["action"].item()]*r["windows"])
                values.extend(local)
            if not values:raise ValueError("Validation split required for checkpoint selection")
            return float(np.mean(values))
        finally:restore_rng(before);self.core.train()

    def fit(self,epochs,max_updates=None):
        if epochs<1 or (max_updates is not None and max_updates<1):raise ValueError("Positive training budget required")
        device=self.params[0].device
        while not self.early_stopped and self.epoch<epochs and (max_updates is None or self.updates<max_updates):
            if not self.order:self.build_order()
            self.core.train();self.optimizer.zero_grad(set_to_none=True)
            batch_loss=_BatchLoss(self.core,self.loss_reduction=="per_unroll")
            while self.cursor<len(self.order):
                n,start,stop=self.order[self.cursor];ep=Episode(self.entries[n],self.root,device)
                length=min(stop-start,self.effective_batch-batch_loss.windows)
                predicted=n in self.predicted_entries
                if self.replay_protocol=="legacy_bernoulli":
                    predicted=self.epoch>0 and random.random()<.5
                r=replay_window(self.core,self.bridge,ep,start,length,self.statistics,predicted,self.threshold,self.batch_provider)
                batch_loss.add(r)
                del r
                if start+length<stop:self.order[self.cursor]=(n,start+length,stop)
                else:self.cursor+=1
                if batch_loss.windows>=self.effective_batch or self.cursor==len(self.order):break
            loss=batch_loss.finish(self.params)
            torch.nn.utils.clip_grad_norm_(self.params,1.);self.optimizer.step();self.updates+=1
            metrics=dict(epoch=self.epoch+1,update=self.updates,train_loss=loss,action_windows=batch_loss.windows,
                         loss_reduction=self.loss_reduction)
            if not batch_loss.legacy:
                metrics["auxiliary_query_counts"]=batch_loss.counts
            del batch_loss
            with (self.output/"metrics.jsonl").open("a") as f:f.write(json.dumps(metrics)+"\n")
            completed_epoch=self.cursor==len(self.order)
            if completed_epoch or self.updates==max_updates:
                val=self.validate()
                validation_epoch=self.epoch+1
                if completed_epoch:
                    self.epoch+=1;self.order=[];self.cursor=0
                if self.update_validation(val,completed_epoch=completed_epoch):self.save("best.pt")
                with (self.output/"metrics.jsonl").open("a") as f:f.write(json.dumps(dict(epoch=validation_epoch,completed_epoch=completed_epoch,update=self.updates,val_action_loss=val,best_val_action_loss=self.best,validation_checks=self.validation_checks,bad_validations=self.bad_validations,early_stopped=self.early_stopped))+"\n")
            self.save("last.pt")
        reason="early_stopping" if self.early_stopped else ("max_updates" if max_updates is not None and self.updates>=max_updates else "max_epochs")
        summary=dict(stop_reason=reason,completed_epochs=self.epoch,optimizer_updates=self.updates,
                     validation_checks=self.validation_checks,partial_validation_checks=self.partial_validation_checks,bad_validations=self.bad_validations,
                     best_val_action_loss=self.best if math.isfinite(self.best) else None,
                     selected_checkpoint="best.pt" if (self.output/"best.pt").is_file() else None,
                     maximum_epochs=epochs,maximum_updates=max_updates,early_stopping=self.early_stopping_config,
                     replay_protocol=self.replay_protocol,loss_reduction=self.loss_reduction)
        (self.output/"training_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
