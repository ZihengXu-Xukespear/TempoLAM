"""Frozen features and the official UVD boundary-discovery entrypoint."""
import numpy as np
import torch

UVD_COMMIT="e7d657a35912273604edeb1f1d7016bdfc206596"

def discover_boundaries(features,*,min_interval,smooth_method,window_length=None,**smoothing):
    from ._vendor.uvd.decomp import embedding_decomp
    x=np.asarray(features,dtype=np.float32)
    if x.ndim!=2 or len(x)<2 or not np.isfinite(x).all():raise ValueError("Invalid feature trajectory")
    _,meta=embedding_decomp(x,min_interval=min_interval,smooth_method=smooth_method,window_length=window_length,fill_embeddings=False,**smoothing)
    b=np.unique([0,*meta.milestone_indices,len(x)-1]).astype(np.int64)
    if np.any(np.diff(b)<=0):raise ValueError("Invalid UVD boundaries")
    return b

class DINOFeatures:
    def __init__(self,source,weights,device="cuda",image_size=224):
        self.model=torch.hub.load(source,"dinov2_vitb14",source="local",pretrained=False).to(device).eval().requires_grad_(False)
        state=torch.load(weights,map_location="cpu",weights_only=True)
        self.model.load_state_dict(state,strict=True)
        self.device=device;self.image_size=image_size
    @torch.no_grad()
    def __call__(self,images):
        # RGB PIL images; explicit transform is recorded with exported feature caches.
        from torchvision.transforms import Compose,Resize,CenterCrop,ToTensor,Normalize,InterpolationMode
        tfm=Compose([Resize(self.image_size,interpolation=InterpolationMode.BICUBIC),CenterCrop(self.image_size),ToTensor(),Normalize((.485,.456,.406),(.229,.224,.225))])
        x=torch.stack([tfm(im.convert("RGB")) for im in images]).to(self.device)
        out=self.model.forward_features(x)
        return torch.cat([out["x_norm_clstoken"],out["x_norm_patchtokens"].mean(1)],-1)

def pooled_instruction(model,tokenizer,instruction,device):
    """Pool native contextual language-encoder outputs over valid instruction tokens."""
    tokens=tokenizer(instruction,return_tensors="pt").to(device)
    with torch.no_grad():
        base=getattr(model.vlm,"model",model.vlm)
        encoder=getattr(base,"language_model",None)
        if encoder is None:raise TypeError("Native contextual language encoder is unavailable")
        result=encoder(input_ids=tokens["input_ids"],attention_mask=tokens["attention_mask"],use_cache=False,return_dict=True)
        x=result.last_hidden_state
        mask=tokens["attention_mask"].to(x.dtype)[...,None]
        return (x*mask).sum(1)/mask.sum(1).clamp_min(1)


def action_statistics(action_config):
    """Return one mean/std per coordinate when the native statistics are time-invariant."""
    tables = []
    for key in ("mean", "std"):
        value = action_config[key]
        if torch.is_tensor(value):
            value = value.detach().float().cpu().numpy()
        table = np.asarray(value, dtype=np.float32)
        if table.ndim == 3 and table.shape[0] == 1:
            table = table[0]
        if table.ndim == 1:
            table = table[None]
        if table.ndim != 2 or not table.size or not np.isfinite(table).all():
            raise ValueError(f"Invalid native {key} table; expected finite [D], [H,D] or [1,H,D]")
        tables.append(table)
    mean, std = tables
    if mean.shape != std.shape or (std < 0).any():
        raise ValueError("Native mean/std shapes must match and std must be nonnegative")
    if not (mean == mean[:1]).all() or not (std == std[:1]).all():
        raise ValueError("Horizon-dependent action statistics require the original chunk offset for each command")
    return mean[0], std[0]


def normalize_commands(raw, action_config):
    """Normalize an executed command stream with the native processor's validity mask."""
    x = np.asarray(raw, dtype=np.float32)
    mean, std = action_statistics(action_config)
    if x.ndim != 2 or x.shape[1] != len(mean) or not np.isfinite(x).all():
        raise ValueError("Expected finite commands matching the native action width")
    return np.divide(x - mean, std, out=np.zeros_like(x), where=std > 1e-5)
