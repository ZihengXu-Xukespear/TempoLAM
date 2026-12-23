"""Create an isolated Linux policy environment; never install simulator into it."""
import argparse,json,os,subprocess,sys,venv
from pathlib import Path

FLASH_PREFLIGHT = """import os, shutil, subprocess
import torch
from torch.utils.cpp_extension import CUDA_HOME
if not torch.cuda.is_available():
    raise RuntimeError('A CUDA GPU is required to build and verify FlashAttention')
nvcc = shutil.which('nvcc') or (os.path.join(CUDA_HOME, 'bin', 'nvcc') if CUDA_HOME else None)
if not nvcc or not os.path.isfile(nvcc):
    raise RuntimeError('CUDA toolkit nvcc is required for a local FlashAttention build')
subprocess.run([nvcc, '--version'], check=True)
if not (shutil.which('c++') or shutil.which('g++')):
    raise RuntimeError('A C++ compiler is required')
print('PyTorch CUDA:', torch.version.cuda)
"""
FLASH_VERIFY = """import torch
import flash_attn
from flash_attn import flash_attn_func
assert torch.cuda.is_available(), 'CUDA GPU required'
q = torch.randn(1, 8, 2, 64, device='cuda', dtype=torch.float16)
flash_attn_func(q, q, q).sum().item()
print('FlashAttention CUDA verification passed', flash_attn.__version__)
"""

def flash_repair_commands(python, package_index="https://pypi.org/simple"):
    python = str(python)
    return [
        [python, "-c", FLASH_PREFLIGHT],
        [python, "-m", "pip", "install", "--no-cache-dir", "--no-binary=flash-attn",
         "--no-deps", "--no-build-isolation", "--force-reinstall",
         "flash-attn==2.8.3", "--index-url", package_index],
        [python, "-c", FLASH_VERIFY],
    ]

def install_commands(python,root,profiles,torch_build,package_index="https://pypi.org/simple",flash_source=False,skip_flash=False):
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
        if profile == 'robodojo-policy' and flash_source:
            commands.append([str(python), "-c", FLASH_PREFLIGHT])
        flags = ['--no-build-isolation'] if profile=='robodojo-policy' else []
        if profile=='robodojo-policy' and flash_source:
            flags += ['--no-cache-dir', '--no-binary=flash-attn']
        if profile=='robodojo-policy' and skip_flash:
            # The native profile contains one pinned requirement per line.
            dependencies = [line.strip() for line in requirement.read_text(encoding="utf-8").splitlines()
                            if line.strip() and not line.lstrip().startswith(("#", "flash-attn=="))]
        else:
            dependencies = ["-r", str(requirement)]
        commands.append([str(python),"-m","pip","install",*flags,*dependencies,"--index-url",package_index])
        if profile == 'robodojo-policy' and flash_source:
            commands.append([str(python), "-c", FLASH_VERIFY])
    commands.append([str(python),"-m","pip","install","--no-deps","--no-build-isolation",str(root)])
    commands.append([str(python),"-m","pip","check"])
    return commands

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--venv",required=True);p.add_argument("--profile",choices=["core","xr1","analysis","uvd","data","robodojo-policy"],nargs="+",default=["xr1","analysis"])
    p.add_argument("--torch-build",choices=["cu128"],default="cu128");p.add_argument("--dry-run",action="store_true")
    p.add_argument("--flash-attn-source", action="store_true", help="Build FlashAttention locally for the RoboDojo profile")
    p.add_argument("--skip-flash-attn", action="store_true", help="Install RoboDojo policy dependencies without FlashAttention")
    p.add_argument("--repair-flash-attn", action="store_true", help="Rebuild only FlashAttention in an existing policy environment")
    p.add_argument("--index-url",default="https://pypi.org/simple",help="Package index for non-PyTorch dependencies")
    a=p.parse_args();root=Path(__file__).resolve().parents[1];dest=Path(a.venv).resolve()
    if dest==root or root in dest.parents:raise ValueError("Create environments outside the supplementary source directory")
    if sys.version_info[:2]!=(3,12):raise RuntimeError("Use Python 3.12 for the policy environment; RoboDojo simulator has a separate Python 3.11 environment")
    executable=dest/("Scripts/python.exe" if os.name=="nt" else "bin/python")
    if "robodojo-policy" in a.profile and set(a.profile)-{"robodojo-policy","data"}:raise ValueError("Native RoboDojo policy uses its own pinned environment; only the data profile may be added")
    if (a.flash_attn_source or a.repair_flash_attn or a.skip_flash_attn) and 'robodojo-policy' not in a.profile:
        p.error("FlashAttention options require --profile robodojo-policy")
    if sum((a.skip_flash_attn, a.flash_attn_source, a.repair_flash_attn)) > 1:
        p.error("Choose one FlashAttention installation mode")
    if a.repair_flash_attn:
        commands=flash_repair_commands(executable,a.index_url)
    else:
        commands=install_commands(executable,root,a.profile,a.torch_build,a.index_url,a.flash_attn_source,a.skip_flash_attn)
    if a.dry_run:print(json.dumps(commands,indent=2));return
    if 'robodojo-policy' in a.profile and os.name!='posix':raise RuntimeError('Install the native RoboDojo CUDA/FlashAttention policy profile on Linux; use the Linux GPU environment')
    if a.repair_flash_attn:
        if not (dest/"pyvenv.cfg").is_file() or not executable.is_file():
            raise ValueError("Repair requires an existing virtual environment")
    else:
        if dest.exists():raise FileExistsError("Choose a new environment directory; existing environments are preserved")
        venv.EnvBuilder(with_pip=True).create(dest)
    env=os.environ.copy()
    if a.flash_attn_source or a.repair_flash_attn:
        env["FLASH_ATTENTION_FORCE_BUILD"]="TRUE"
    for command in commands:subprocess.run(command,check=True,env=env)
    print("Environment installed. Run check_environment.py and check_gpu.py with its Python executable.")
if __name__=="__main__":main()
