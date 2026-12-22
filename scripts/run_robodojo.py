"""Install the TempoLAM callback or launch the official policy/simulator entrypoints."""
import argparse,json,os,shutil,subprocess
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--robodojo-root",required=True);p.add_argument("--config",required=True)
    p.add_argument("--stage",choices=["install-plugin","policy-server","evaluate"],required=True)
    p.add_argument("--python",help="Policy Python3.12 or simulator Python3.11, according to stage");p.add_argument("--device-id",type=int,default=0);p.add_argument("--dry-run",action="store_true")
    a=p.parse_args();package=Path(__file__).resolve().parents[1];repo=Path(a.robodojo_root).resolve();xpl=repo/"XPolicyLab";cfg=json.loads(Path(a.config).read_text())
    if cfg.get("bench_name")!="RoboDojo" or cfg.get("eval_batch") is not False:raise ValueError("Use RoboDojo single-environment configuration")
    if cfg.get("policy_name")!="TempoLAM":raise ValueError("Set policy_name=TempoLAM")
    plugin=xpl/"policy/TempoLAM"
    if a.stage=="install-plugin":
        if not xpl.is_dir():raise FileNotFoundError("Initialize the pinned XPolicyLab submodule first")
        if a.dry_run:print(json.dumps({"copy_from":"integrations/robodojo","plugin_directory":str(plugin),"configuration":"deploy.yml"}));return
        if plugin.exists():raise FileExistsError("Choose a checkout without an existing TempoLAM plugin; preserve prior work")
        plugin.mkdir(parents=True)
        for f in (package/"integrations/robodojo").glob("*.py"):shutil.copy2(f,plugin/f.name)
        # JSON is a YAML subset accepted by the upstream yaml.safe_load.
        (plugin/"deploy.yml").write_text(json.dumps(cfg,indent=2)+"\n");return
    if not a.python:p.error("Specify the Python executable from the correct isolated environment")
    if not (plugin/"deploy.yml").is_file():raise FileNotFoundError("Install the callback first")
    deployed=json.loads((plugin/"deploy.yml").read_text())
    if deployed!=cfg:raise ValueError("The supplied and installed deployment configurations differ")
    env=os.environ.copy();env["PYTHONPATH"]=os.pathsep.join([str(repo),str(xpl),str(xpl/"policy/Xiaomi_Robotics_1/xiaomi_robotics_1/xr1"),env.get("PYTHONPATH","")])
    env["CUDA_VISIBLE_DEVICES"]=str(a.device_id)
    if a.stage=="policy-server":
        command=[a.python,str(xpl/"setup_policy_server.py"),"--config_path",str(plugin/"deploy.yml")]
    else:
        command=[a.python,str(repo/"src/eval_client/main.py"),"--task_name",cfg["task_name"],"--env_cfg_type",cfg["env_cfg_type"],"--num_envs","1","--enable_cameras","--device_id","0","--policy_name","TempoLAM","--port",str(cfg["port"]),"--protocol","ws","--policy_server_url","ws://"+cfg["host"]+":"+str(cfg["port"]),"--seed",str(cfg["seed"]),"--host",cfg["host"],"--headless","--additional_info",str(cfg.get("additional_info","supplementary"))]
    if a.dry_run:print(json.dumps(command,indent=2));return
    subprocess.run(command,cwd=repo,env=env,check=True)
if __name__=="__main__":main()
