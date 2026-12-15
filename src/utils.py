import os
import numpy as np
import gymnasium as gym
import metaworld
import metaworld.policies as policies
import json
from PIL import Image

def add_expt_config(arglist):
    # Load config file and merge into arglist
    config_path = os.path.join("./config", f"{arglist.expt}.json")
    with open(config_path) as f:
        cfg = json.load(f)
    for k, v in cfg.items():
        setattr(arglist, k, v)
    return arglist

def get_task_details(task_id):
    with open("./src/metaworld_config.json") as f:
        data = json.load(f)
    TASK_DESCRIPTIONS = data.get("TASK_DESCRIPTIONS")
    TASK_NAME_TO_ID = data.get("TASK_NAME_TO_ID")
    TASK_ID_TO_NAME = {value: key for key, value in TASK_NAME_TO_ID.items()}
    task_name = TASK_ID_TO_NAME[task_id]
    task_description = TASK_DESCRIPTIONS[task_name]
    return task_name, task_description

class CustomWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.camera_ids = [2, 5] # "corner2: 2", "gripperPOV: 5"
        self.env.unwrapped.model.cam_pos[2] = [0.75, 0.075, 0.7] # change position of corner2 camera
        self.observation_space = gym.spaces.Dict(
            {
                "image": gym.spaces.Box(
                    low=0,
                    high=255,
                    shape=(2, 224, 224, 3),
                    dtype=np.uint8,
                ),
                "proprio": gym.spaces.Box(
                    low=-1000.0,
                    high=1000.0,
                    shape=(4,),
                    dtype=np.float32,
                ),
                "raw": gym.spaces.Box(
                    low=-1000.0,
                    high=1000.0,
                    shape=(39,),
                    dtype=np.float32,
                ),
            }
        )
        self.action_space = gym.spaces.Box(low=-1, high=1, shape=(4,), dtype=np.float32)

    def get_images(self):
        images = []
        for camera_id in self.camera_ids:
            self.env.unwrapped.mujoco_renderer.camera_id = camera_id
            image = self.env.unwrapped.mujoco_renderer.render(render_mode="rgb_array").copy()
            if camera_id == 2:
                image = np.flip(image, (0,1))
            # images.append(np.transpose(image, (2,0,1))) # do this to get (C, H, W)
            images.append(image)
        return np.array(images)

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        obs_dict = {}
        obs_dict['raw'] = obs.copy()
        obs_dict['proprio'] = obs[:4].copy()
        obs_dict['image'] = self.get_images()
        return obs_dict, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        obs_dict = {}
        obs_dict['raw'] = obs.copy()
        obs_dict['proprio'] = obs[:4].copy()
        obs_dict['image'] = self.get_images()
        return obs_dict, reward, terminated, truncated, info

def make_single_task(arglist, task_name):
    if not arglist.vectorize:
        env = gym.make('Meta-World/MT1', env_name=task_name, render_mode="rgb_array",\
                        camera_id=arglist.camera_id ,height=arglist.image_height,width=arglist.image_width)
        env = CustomWrapper(env)

    else:
        env = gym.vector.AsyncVectorEnv(
            [lambda: CustomWrapper(gym.make('Meta-World/MT1', env_name=task_name, render_mode='rgb_array', 
                                            camera_id=arglist.camera_id ,height=arglist.image_height,width=arglist.image_width)) 
            for i in range(arglist.num_envs)], 
            shared_memory=True, 
            context=arglist.mp_context, 
            autoreset_mode=gym.vector.AutoresetMode.DISABLED
        )

    return env

def get_expert_policy(task_name):
    with open("./src/metaworld_config.json") as f:
        data = json.load(f)
    TASK_POLICY_MAPPING = data.get("TASK_POLICY_MAPPING")
    return getattr(policies, TASK_POLICY_MAPPING[task_name])()

def log_image(float_rgb_array, path):
    rgb_img = Image.fromarray(np.transpose((float_rgb_array*255).astype(np.uint8), (1,2,0)))
    rgb_img.save(path)