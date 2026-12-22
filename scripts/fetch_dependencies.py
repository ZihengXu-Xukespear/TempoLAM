"""Fetch pinned public source checkouts outside the submission directory; no weights/data."""
import argparse,json,subprocess
from pathlib import Path

def checkout(item,path,dry_run=False):
    commands=[["git","clone","--filter=blob:none","--no-checkout",item["url"],str(path)],
              ["git","-C",str(path),"fetch","origin",item["revision"]],
              ["git","-C",str(path),"checkout","--detach",item["revision"]]]
    if path.exists() and not dry_run:
        sha=subprocess.check_output(["git","-C",str(path),"rev-parse","HEAD"],text=True).strip()
        if sha!=item["revision"]:raise ValueError("Existing checkout has a different revision: "+item["name"])
        return
    if dry_run:print(json.dumps(commands,indent=2));return
    for command in commands:subprocess.run(command,check=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--destination",required=True);p.add_argument("--names",nargs="+",required=True);p.add_argument("--dry-run",action="store_true")
    a=p.parse_args();root=Path(__file__).resolve().parents[1];dst=Path(a.destination).resolve()
    if dst==root or root in dst.parents:raise ValueError("Dependency checkouts belong outside submitted source")
    manifest=json.loads((root/"environment/upstreams.json").read_text());items={x["name"]:x for x in manifest["repositories"]}
    if set(a.names)-set(items):p.error("Unknown dependency name")
    if not a.dry_run:dst.mkdir(parents=True,exist_ok=True)
    for name in a.names:checkout(items[name],dst/name,a.dry_run)
    if "robodojo" in a.names:
        command=["git","-C",str(dst/"robodojo"),"submodule","update","--init","--recursive"]
        if a.dry_run:print(json.dumps(command));return
        subprocess.run(command,check=True)
        for name,sha in manifest["robodojo_gitlinks"].items():
            actual=subprocess.check_output(["git","-C",str(dst/"robodojo"/name),"rev-parse","HEAD"],text=True).strip()
            if actual!=sha:raise RuntimeError("Unexpected submodule revision: "+name)
if __name__=="__main__":main()
