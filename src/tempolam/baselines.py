"""Matched-input diagnostic alternatives to the ECE Transformer."""
import torch
from torch import nn
from .models import TempoLAMCore,mlp

class PoolingECE(TempoLAMCore):
    def __init__(self,config=None,variant="full"):
        super().__init__(config,variant)
        del self.ece_transformer
        self.pool_mlp=mlp(256*(2+self.config.memory),560,256)
        del self.type_embedding
        del self.position_embedding
    def encode_context(self,states,memory,language):
        b,n,_=states.shape;k=memory.shape[1]
        mem=self.memory_projection(memory)
        mem=torch.cat([mem,mem.new_zeros(b,self.config.memory-k,256)],1).flatten(1)
        lang=self.language_projection(language)
        # A context per prefix preserves the exact causal query interface.
        return torch.stack([self.pool_mlp(torch.cat([states[:,:j+1].mean(1),lang,mem],-1)) for j in range(n)],1)

class GRUECE(TempoLAMCore):
    def __init__(self,config=None,variant="full"):
        super().__init__(config,variant)
        del self.ece_transformer
        self.gru=nn.GRU(256,576,batch_first=True)
        self.gru_output=nn.Linear(576,256)
    def encode_context(self,states,memory,language):
        prefix=torch.cat([self.language_projection(language)[:,None],self.memory_projection(memory)],1)
        x=torch.cat([prefix,states],1)
        types=torch.tensor([0]+[1]*memory.shape[1]+[2]*states.shape[1],device=x.device)
        positions=torch.tensor([0]+list(range(1,memory.shape[1]+1))+list(range(1+self.config.memory,1+self.config.memory+states.shape[1])),device=x.device)
        x=x+self.type_embedding(types)[None]+self.position_embedding(positions)[None]
        y,_=self.gru(x)
        return self.gru_output(y[:,prefix.shape[1]:])
