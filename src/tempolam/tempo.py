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


def _ticks(knots, duration):
    """Map ordered source knots to distinct ticks, reserving room for later knots."""
    target = np.rint(knots * (duration / knots[-1])).astype(int)
    for i in range(1, len(target)):
        target[i] = min(max(target[i], target[i-1]+1), duration-(len(target)-1-i))
    return target


def _motion_grid(path, duration, switches):
    """Use a shared clock for geometric turns, stops and discrete transitions."""
    if duration == 0:
        return np.array([len(path)-1]), len(path) > 1
    delta = np.diff(path, axis=0)
    length = np.linalg.norm(delta, axis=1, keepdims=True)
    direction = delta / np.where(length > 0, length, 1.)
    changes = np.linalg.norm(np.diff(direction, axis=0), axis=1) > 1e-8
    knots = np.unique(np.r_[0, np.flatnonzero(changes)+1, switches, len(path)-1])
    simplified = len(knots) > duration+1
    while len(knots) > duration+1:
        left, mid, right = knots[:-2], knots[1:-1], knots[2:]
        fraction = ((mid-left)/(right-left))[:, None]
        chord = path[left] + fraction*(path[right]-path[left])
        error = np.linalg.norm(path[mid]-chord, axis=1)
        # Protect gripper transitions when the requested grid can represent them.
        protected = np.isin(mid, switches)
        if not protected.all():
            error[protected] = np.inf
        least = np.argmin(error)
        knots = np.delete(knots, least+1)
    return np.interp(np.arange(duration+1), _ticks(knots, duration), knots), simplified


def retime_actions(actions,speed,motion_indices,discrete_indices,incremental=True,
                   *,preserve_turns=True,diagnostics=None):
    """Retime the command reference over the quantized duration.

    Continuous increments are reconstructed before resampling. Reserve ticks for
    changes of direction and discrete runs when possible. The uniform grid is
    available for reproducing earlier evaluations with preserve_turns=False.
    """
    a=np.asarray(actions,dtype=np.float64)
    if a.ndim!=2 or not len(a) or not np.isfinite(a).all() or not np.isfinite(speed) or speed<=0:
        raise ValueError("Expected a finite nonempty command matrix and positive speed")
    motion=list(motion_indices);discrete=list(discrete_indices)
    if sorted(motion+discrete)!=list(range(a.shape[1])):
        raise ValueError("Partition all command fields exactly once")
    n=max(1,int(np.floor(len(a)/speed+.5)))
    if diagnostics is not None:
        diagnostics["approximated"] = False
    if n==len(a):
        return np.asarray(actions).copy()

    source_ticks=len(a)
    out=np.empty((n,a.shape[1]))
    path=a[:,motion]
    if incremental:
        path=np.vstack((np.zeros(len(motion)),path.cumsum(axis=0)))
    duration=n if incremental else n-1
    if preserve_turns and len(path)>1:
        switches=np.flatnonzero(np.any(np.diff(a[:,discrete],axis=0)!=0,axis=1))+1
        positions,approximate=_motion_grid(path,duration,switches)
        starts=np.floor(positions[:n]).astype(int)
        if diagnostics is not None:
            diagnostics["approximated"]=approximate
    else:
        positions=np.linspace(0,len(path)-1,duration+1) if duration else [len(path)-1]
        starts=(np.arange(n)*source_ticks)//n
    for j,trace in zip(motion,path.T):
        sampled=np.interp(positions,np.arange(len(path)),trace)
        out[:,j]=np.diff(sampled) if incremental else sampled
    out[:,discrete]=a[starts][:,discrete]
    out[-1,discrete]=a[-1,discrete]
    dtype=np.result_type(np.asarray(actions).dtype,np.float32)
    return out.astype(dtype)

def observation_indices(timestamps,interval):
    t=np.asarray(timestamps,float)
    if interval<=0 or np.any(np.diff(t)<=0):raise ValueError("Positive interval/increasing time required")
    queries=np.arange(t[0],t[-1]+1e-10,interval)
    return np.unique(np.searchsorted(t,queries,side="right")-1)
