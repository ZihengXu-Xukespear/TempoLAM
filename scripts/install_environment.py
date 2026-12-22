"""Create an isolated Linux policy environment; never install simulator into it."""
import argparse,json,os,subprocess,sys,venv
from pathlib import Path

def install_commands(python,root,profiles,torch_build,package_index="https://pypi.org/simple"):
    if torch_build != 'cu128':
        raise ValueError('Use the CUDA 12.8 build for this GPU environment')
    native="xr1" in profiles or "robodojo-policy" in profiles
    wheels=["torch==2.8.0"]+(["torchvision==0.23.0"] if native else [])
    commands=[[str(python),"-m","pip","install",*wheels,"--index-url","https://download.pytorch.org/whl/"+torch_build]]
    if 'robodojo-policy' in profiles:
        commands.append([str(python),'-m','pip','install','ninja==1.13.0','packaging','wheel','setuptools','--index-url',package_index])
    for profile in profiles:
        requirement=root/"environment"/("requirements-"+profile+".txt")
        if not requirement.is_file():raise FileNotFoundError(requirement.name)
        commands.append([str(python),"-m","pip","install",*(['--no-build-isolation'] if profile=='robodojo-policy' else []),"-r",str(requirement),"--index-url",package_index])
    commands.append([str(python),"-m","pip","install","--no-deps","--no-build-isolation",str(root)])
    commands.append([str(python),"-m","pip","check"])
    return commands

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--venv",required=True);p.add_argument("--profile",choices=["core","xr1","analysis","uvd","data","robodojo-policy"],nargs="+",default=["xr1","analysis"])
    p.add_argument("--torch-build",choices=["cu128"],default="cu128");p.add_argument("--dry-run",action="store_true")
    p.add_argument("--index-url",default="https://pypi.org/simple",help="Package index for non-PyTorch dependencies")
    a=p.parse_args();root=Path(__file__).resolve().parents[1];dest=Path(a.venv).resolve()
    if dest==root or root in dest.parents:raise ValueError("Create environments outside the supplementary source directory")
    if sys.version_info[:2]!=(3,12):raise RuntimeError("Use Python 3.12 for the policy environment; RoboDojo simulator has a separate Python 3.11 environment")
    executable=dest/("Scripts/python.exe" if os.name=="nt" else "bin/python")
    if "robodojo-policy" in a.profile and set(a.profile)-{"robodojo-policy","data"}:raise ValueError("Native RoboDojo policy uses its own pinned environment; only the data profile may be added")
    commands=install_commands(executable,root,a.profile,a.torch_build,a.index_url)
    if a.dry_run:print(json.dumps(commands,indent=2));return
    if 'robodojo-policy' in a.profile and os.name!='posix':raise RuntimeError('Install the native RoboDojo CUDA/FlashAttention policy profile on Linux; use the Linux GPU environment')
    if dest.exists():raise FileExistsError("Choose a new environment directory; existing environments are preserved")
    venv.EnvBuilder(with_pip=True).create(dest)
    for command in commands:subprocess.run(command,check=True)
    print("Environment installed. Run check_environment.py and check_gpu.py with its Python executable.")
if __name__=="__main__":main()
