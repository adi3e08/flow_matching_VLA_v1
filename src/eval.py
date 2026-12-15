import warnings
warnings.filterwarnings("ignore")
import os
import subprocess
import time
import argparse
import numpy as np
import torch
import gymnasium as gym
import metaworld
from src.utils import make_single_task, get_expert_policy, add_expt_config, get_task_details
from src.metaworld_dataset import start_ffmpeg_writer, MetaworldProcessedDataset
from src.model import CLIP, FlowMatchingPolicy

TASKS = 50

def parse_args():
    parser = argparse.ArgumentParser("Flow matching")
    parser.add_argument("--expt", type=str, default="expt_1", help="expt name")
    parser.add_argument("--mode", type=str, default="flow_matching", help="expert / flow_matching")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ckpt", type=str, default="25.ckpt")
    parser.add_argument("--display", action=argparse.BooleanOptionalAction)
    arglist = parser.parse_args()
    arglist = add_expt_config(arglist)
    return arglist

def main():
    arglist = parse_args()

    np.random.seed(arglist.seed)
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(arglist.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    video_dir = os.path.join("./videos", arglist.expt)
    os.makedirs(video_dir, exist_ok=True)

    if arglist.mode == "flow_matching":
        clip = CLIP(arglist)
        model_dir = os.path.join("./models", arglist.expt)
        checkpoint_path = os.path.join(model_dir, arglist.ckpt)
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        policy = FlowMatchingPolicy(arglist).to(device)
        policy.load_state_dict(checkpoint['model'])
        policy.eval()

    # for task_id in [15, 26, 27, 36, 29, 6, 18, 11, 20, 48]:
    for task_id in range(TASKS):
        task_name, task_description = get_task_details(task_id)
        if arglist.mode == "expert":
            policy = get_expert_policy(task_name)
        
        elif arglist.mode == "flow_matching":
            policy.warmup(task_description, clip)
        print(task_id, task_name, task_description)

        t1 = time.time()
        env = make_single_task(arglist, task_name)
            
        required_episodes = 3
        episodes = 0
        successful = 0
        
        video_stream = [start_ffmpeg_writer(arglist, os.path.join(video_dir, f"video_{task_id}_cam_{ncam}.mp4")) 
                    for ncam in range(1)] #range(arglist.num_cams)
        
        buffer = [[] for env_id in range(arglist.num_envs)]
        
        o, info = env.reset(seed=arglist.seed)
        while True:
            if arglist.mode == "expert":
                a = np.array([[np.clip(policy.get_action(o_),-1.0,1.0) for o_ in o['raw']]])
                T_act = 1

            elif arglist.mode == "flow_matching":
                a = policy.sample(o, clip)
                T_act = arglist.T_act

            for t in range(T_act):    
                o_1, r, terminated, truncated, info = env.step(a[t])
                success = info['success'].copy().astype(bool)
                done = np.logical_or(np.logical_or(terminated, truncated), success)
                o = o_1
                
                for env_id in range(arglist.num_envs):
                    buffer[env_id].append(o['image'][env_id])

                if np.any(done):
                    for env_id in range(arglist.num_envs):
                        if done[env_id]:
                            episodes += 1
                            if success[env_id]:
                                buffer[env_id] = np.array(buffer[env_id])
                                
                                # Add episode data to video stream
                                for ncam in range(1): #range(arglist.num_cams):
                                    video_stream[ncam].stdin.write(np.array(buffer[env_id])[:,ncam].tobytes())

                                successful += 1
                                
                                if successful == required_episodes:
                                    break
                            
                            buffer[env_id] = []

                    if successful == required_episodes:
                        break

                    o_reset, info_reset = env.reset(options={"reset_mask": done})
                    for key in o.keys():
                        o[key][done] = o_reset[key][done]

            if successful == required_episodes:
                break

        for p in video_stream:
            stdout, stderr = p.communicate()

        t2 = time.time()
        env.close()
        print(f"Time taken: {t2-t1:.2f} seconds for {episodes} episodes.")
        print(f"Success rate: {successful/episodes} ")
        print("")

if __name__ == '__main__':
    main()