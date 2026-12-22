"""Causal Event Content Encoder and history-conditioned Adaptive Temporal Mapper."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F

@dataclass
class ModelConfig:
    visual_dim: int = 1536
    proprio_dim: int = 60
    action_dim: int = 60
    language_dim: int = 2560
    token_dim: int = 1024
    history: int = 8
    memory: int = 8
    kappa: float = 0.5
    command_window: float = 0.5
    dropout: float = 0.0

def mlp(a,h,b):
    return nn.Sequential(nn.Linear(a,h),nn.GELU(),nn.Linear(h,b))

class TempoLAMCore(nn.Module):
    _state_modules = ("visual_projection", "proprio_projection", "state_norm")
    _ece_modules = ("language_projection", "memory_projection", "type_embedding",
                    "position_embedding", "ece_transformer", "event_head",
                    "boundary_head", "event_residual", "effect_decoder")
    _atm_modules = ("motion_projection", "atm_mapper", "tempo_residual")

    def __init__(self, config=None, variant="full"):
        super().__init__()
        self.config = config or ModelConfig()
        c=self.config
        if variant not in ("full","ece_only","atm_only","native"):
            raise ValueError("Unknown ablation: "+variant)
        self.variant=variant
        self.visual_projection=nn.Linear(c.visual_dim,256)
        self.proprio_projection=nn.Linear(c.proprio_dim,256)
        self.state_norm=nn.LayerNorm(256)
        self.language_projection=nn.Linear(c.language_dim,256)
        self.memory_projection=nn.Linear(128,256)
        self.type_embedding=nn.Embedding(3,256)
        self.position_embedding=nn.Embedding(1+c.memory+c.history,256)
        self.ece_transformer=nn.ModuleList([
            nn.TransformerEncoderLayer(256,8,1024,dropout=c.dropout,activation="gelu",norm_first=True,batch_first=True)
            for _ in range(2)])
        self.event_head=nn.Linear(256,128)
        self.boundary_head=mlp(640,128,1)
        self.motion_projection=nn.Linear(c.visual_dim,64,bias=False)
        self.atm_mapper=mlp(512+2*c.action_dim,128,64)
        self.event_residual=mlp(128,256,c.token_dim)
        self.tempo_residual=mlp(64,256,c.token_dim)
        self.effect_decoder=mlp(128,256,c.visual_dim)
        for m in (self.event_residual,self.tempo_residual):
            nn.init.zeros_(m[-1].weight); nn.init.zeros_(m[-1].bias)
        self.has_ece = variant in ("full", "ece_only")
        self.has_atm = variant in ("full", "atm_only")
        self._omitted_modules = set()
        if not self.has_ece:
            self._omit(self._ece_modules)
        if not self.has_atm:
            self._omit(self._atm_modules)
        if variant == "native":
            self._omit(self._state_modules)

    def _omit(self, names):
        for name in names:
            self._omitted_modules.add(name)
            if hasattr(self, name):
                delattr(self, name)

    def for_inference(self):
        self._omit(("effect_decoder",))
        return self.eval()

    def load_state_dict(self, state_dict, strict=True, assign=False):
        # Older checkpoints saved every branch, including frozen ablation modules.
        retained = {key: value for key, value in state_dict.items()
                    if key.split(".", 1)[0] not in self._omitted_modules}
        return super().load_state_dict(retained, strict=strict, assign=assign)

    def encode_states(self, visual, proprio):
        return self.state_norm(self.visual_projection(visual)+self.proprio_projection(proprio))

    def encode_context(self, states, memory, language):
        """Batched dense histories; callers group equal lengths, never pad with valid tokens."""
        c=self.config; b,n,_=states.shape; k=memory.shape[1]
        if not (1<=n<=c.history and k<=c.memory): raise ValueError("History exceeds configured cache")
        prefix=torch.cat([self.language_projection(language)[:,None],self.memory_projection(memory)],1)
        x=torch.cat([prefix,states],1)
        types=torch.tensor([0]+[1]*k+[2]*n,device=x.device)
        # Fixed offsets separate within-group positions independently of memory length.
        pos=torch.tensor([0]+list(range(1,k+1))+list(range(1+c.memory,1+c.memory+n)),device=x.device)
        x=x+self.type_embedding(types)[None]+self.position_embedding(pos)[None]
        length=1+k+n; prefix_len=1+k
        mask=torch.ones(length,length,device=x.device,dtype=torch.bool)
        mask[:prefix_len,:prefix_len]=False
        for j in range(n):mask[prefix_len+j,:prefix_len+j+1]=False
        for layer in self.ece_transformer:x=layer(x,src_mask=mask)
        return x[:,prefix_len:]

    def encode_code(self, context):return F.normalize(self.event_head(context),dim=-1,eps=1e-8)

    def parameter_counts(self):
        total=sum(p.numel() for p in self.parameters())
        auxiliary=sum(p.numel() for p in self.effect_decoder.parameters()) if hasattr(self,"effect_decoder") else 0
        return dict(all_added=total,online=total-auxiliary,training_only=auxiliary,
                    trainable=sum(p.numel() for p in self.parameters() if p.requires_grad))

    def replay(self, sequence, state=None, threshold=0.5, forced_entries=None):
        from .runtime import step, RuntimeState
        state=RuntimeState() if state is None else state
        out=[]
        for j in range(len(sequence["timestamps"])):
            commands=sequence.get("command_history",[[]]*len(sequence["timestamps"]))[j]
            o,state=step(self,state,sequence["visual"][j],sequence["proprio"][j],sequence["language"],
                         float(sequence["timestamps"][j]),commands,threshold,
                         None if forced_entries is None else bool(forced_entries[j]))
            out.append(o)
        return out,state
