"""Shared intervention schedules; independent of policy event decisions."""
import numpy as np

def make_schedule(num_chunks,multiplier,min_hold,max_hold,seed):
    if num_chunks<1 or min_hold<2 or max_hold<min_hold or multiplier<=0:raise ValueError("Invalid schedule")
    rng=np.random.default_rng(seed);out=[];nominal=True
    while len(out)<num_chunks:
        n=int(rng.integers(min_hold,max_hold+1));out.extend([1. if nominal else float(multiplier)]*n);nominal=not nominal
    return np.array(out[:num_chunks])

class UnrepresentablePath(ValueError):
    """The requested control grid has too few ticks for the required path."""


def retime_actions(actions,speed,motion_indices,discrete_indices,incremental=True):
    """Sample the command-coordinate reference uniformly over the quantized duration.

    Continuous increments are reconstructed before resampling. Discrete fields
    are sampled at tick starts, with the final command state retained.
    """
    a=np.asarray(actions,dtype=np.float64)
    if a.ndim!=2 or not len(a) or not np.isfinite(a).all() or not np.isfinite(speed) or speed<=0:
        raise ValueError("Expected a finite nonempty command matrix and positive speed")
    motion=list(motion_indices);discrete=list(discrete_indices)
    if sorted(motion+discrete)!=list(range(a.shape[1])):
        raise ValueError("Partition all command fields exactly once")
    n=max(1,int(np.floor(len(a)/speed+.5)))
    if n==len(a):
        return np.asarray(actions).copy()

    source_ticks=len(a)
    out=np.empty((n,a.shape[1]))
    if incremental:
        positions=np.linspace(0,source_ticks,n+1)
        for j in motion:
            cumulative=np.r_[0.,np.cumsum(a[:,j])]
            sampled=np.interp(positions,np.arange(source_ticks+1),cumulative)
            out[:,j]=np.diff(sampled)
    else:
        # Absolute commands are targets; no initial robot pose is supplied.
        positions=np.linspace(0,source_ticks-1,n) if n>1 else [source_ticks-1]
        for j in motion:
            out[:,j]=np.interp(positions,np.arange(source_ticks),a[:,j])
    starts=(np.arange(n)*source_ticks)//n
    out[:,discrete]=a[starts][:,discrete]
    out[-1,discrete]=a[-1,discrete]
    dtype=np.result_type(np.asarray(actions).dtype,np.float32)
    return out.astype(dtype)

def observation_indices(timestamps,interval):
    t=np.asarray(timestamps,float)
    if interval<=0 or np.any(np.diff(t)<=0):raise ValueError("Positive interval/increasing time required")
    queries=np.arange(t[0],t[-1]+1e-10,interval)
    return np.unique(np.searchsorted(t,queries,side="right")-1)
