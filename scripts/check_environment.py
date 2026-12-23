"""Check the selected release package versions without loading model weights."""
import argparse,importlib.metadata as metadata,json,platform,subprocess
from pathlib import Path

def requirements(path,visited=None):
    visited=set() if visited is None else visited
    path=path.resolve()
    if path in visited:return {}
    visited.add(path);out={}
    for line in path.read_text().splitlines():
        line=line.strip()
        if not line or line.startswith("#"):continue
        if line.startswith("-r "):out.update(requirements(path.parent/line[3:].strip(),visited))
        else:
            name,version=line.split("==",1);out[name]=version
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--profile",choices=["core","xr1","analysis","uvd","data","robodojo-policy"],nargs="+",default=["xr1","analysis"])
    p.add_argument("--source-paths",help="JSON name-to-local-checkout mapping for pinned upstream repos");p.add_argument("--output")
    a=p.parse_args();root=Path(__file__).resolve().parents[1];expected={}
    for name in a.profile:expected.update(requirements(root/"environment"/("requirements-"+name+".txt")))
    import torch
    attention = None
    if 'robodojo-policy' in a.profile:
        from tempolam.robodojo_attention import select_attention
        attention = select_attention()
        if attention == "sdpa":
            expected.pop("flash-attn", None)
    found={};errors=[]
    for name,wanted in expected.items():
        try:version=metadata.version(name)
        except metadata.PackageNotFoundError:version=None
        found[name]=dict(expected=wanted,installed=version)
        if version is None or version.split("+")[0]!=wanted:errors.append("Package version mismatch: "+name)
    sources={}
    if a.source_paths:
        paths=json.loads(Path(a.source_paths).read_text());manifest=json.loads((root/"environment/upstreams.json").read_text())
        for item in manifest["repositories"]:
            if item["name"] not in paths:continue
            proc=subprocess.run(["git","-C",paths[item["name"]],"rev-parse","HEAD"],capture_output=True,text=True)
            sha=proc.stdout.strip();dirty=subprocess.run(["git","-C",paths[item["name"]],"status","--porcelain","--untracked-files=no"],capture_output=True,text=True)
            sources[item["name"]]=dict(expected=item["revision"],installed=sha,tracked_changes=bool(dirty.stdout.strip()))
            if proc.returncode or sha!=item["revision"] or dirty.returncode or dirty.stdout.strip():errors.append("Source revision/cleanliness mismatch: "+item["name"])
    cuda=dict(available=torch.cuda.is_available(),version=torch.version.cuda,device_count=torch.cuda.device_count(),devices=[])
    for i in range(torch.cuda.device_count()):cuda["devices"].append(dict(index=i,name=torch.cuda.get_device_name(i),capability=list(torch.cuda.get_device_capability(i))))
    if not cuda["available"]:errors.append("CUDA is unavailable; install the cu128 policy environment and verify the NVIDIA driver")
    result=dict(python=platform.python_version(),packages=found,cuda=cuda,sources=sources,errors=errors)
    if attention:
        result["robodojo_attention"] = attention
    text=json.dumps(result,indent=2);print(text)
    if a.output:Path(a.output).write_text(text+"\n")
    raise SystemExit(bool(errors))
if __name__=="__main__":main()
