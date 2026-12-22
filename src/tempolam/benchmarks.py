"""Environment adapters. Success is supplied by the benchmark, never inferred from reward."""
import numpy as np

def axis_angle(q):
    q=np.asarray(q,dtype=np.float64);norm=np.linalg.norm(q)
    if norm<1e-12:return np.zeros(3)
    q=q/norm
    if q[3]<0:q=-q
    sine=np.linalg.norm(q[:3])
    return np.zeros(3) if sine<1e-12 else q[:3]/sine*(2*np.arctan2(sine,q[3]))

class RoboCasa:
    command_width=12
    def __init__(self,entry):
        import gymnasium as gym
        import robocasa
        from robocasa.utils.dataset_registry_utils import get_task_horizon
        from robocasa.utils.env_utils import convert_action
        self.env=gym.make("robocasa/"+entry["task"],split=entry.get("split","pretrain"),seed=entry["seed"])
        self.horizon=get_task_horizon(entry["task"]);self.convert_action=convert_action;self.control_hz=20.
    def convert(self,o):
        keys=("video.robot0_agentview_left","video.robot0_agentview_right","video.robot0_eye_in_hand")
        p=np.concatenate([o["state.end_effector_position_relative"],axis_angle(o["state.end_effector_rotation_relative"]),o["state.gripper_qpos"],o["state.base_position"],axis_angle(o["state.base_rotation"])])
        state=np.zeros(60,np.float32);state[:len(p)]=p
        return dict(state=state,images={k:np.asarray(o[k],np.uint8) for k in keys},instruction=o["annotation.human.task_description"])
    def reset(self,seed):o,info=self.env.reset(seed=seed);return self.convert(o),info
    def step(self,action):
        issued=np.asarray(action[:self.command_width],np.float32).copy()
        o,reward,done,truncated,info=self.env.step(self.convert_action(issued.copy()))
        self.last_issued_command=issued
        if "success" not in info:raise KeyError("Official success missing from environment info")
        return self.convert(o),bool(done or truncated),info
    def close(self):self.env.close()

def robocasa_factory(entry):return RoboCasa(entry)
