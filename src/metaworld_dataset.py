import warnings
warnings.filterwarnings("ignore")
import time
import os
import subprocess
import json
import argparse
import numpy as np
import torch
from tqdm import tqdm
from src.utils import make_single_task, get_expert_policy, add_expt_config, get_task_details
import datasets
from torchcodec.decoders import VideoDecoder
import zarr

TASKS = 50

def parse_args():
    parser = argparse.ArgumentParser("Create Dataset")
    parser.add_argument("--expt", type=str, default="expt_1", help="expt name")
    parser.add_argument("--seed", type=int,  default=0)
    arglist = parser.parse_args()
    arglist = add_expt_config(arglist)
    return arglist

def start_ffmpeg_writer(arglist, path):
    width, height = arglist.image_width, arglist.image_height
    fps = arglist.fps
    process = subprocess.Popen(
        [
            'ffmpeg', '-y',
            '-f', 'rawvideo',                # Tell FFmpeg the input is raw bytes
            '-vcodec', 'rawvideo',
            '-pix_fmt', 'rgb24',             # Raw format: 3 channels (RGB), 8 bits per channel
            '-s', f'{width}x{height}',       # Dimensions must match your input frames
            '-r', str(fps),                  # Target framerate
            '-i', '-',                       # '-' instructs FFmpeg to read from stdin
            '-c:v', 'libx264',               # Encode output to H.264
            '-pix_fmt', 'yuv420p',           # Required for standard player compatibility
            path
        ],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE
    )
    return process

def create_raw_dataset():
    arglist = parse_args()
    np.random.seed(arglist.seed)

    keys = ['task_id', 'episode_index', 'frame_index', 'proprio', 'image', 'action', 'success', 'raw']

    data_dir = os.path.join("./metaworld/data/raw", arglist.expt)
    os.mkdir(data_dir)

    for task_id in range(TASKS):
        task_name, task_description = get_task_details(task_id)
        print(task_id, task_name, task_description)
        t1 = time.time()
        env = make_single_task(arglist, task_name)
        expert_policy = get_expert_policy(task_name)
            
        required_episodes = 50
        episodes = 0
        successful = 0

        # Save tabular data
        chunk = {}
        for key in keys:
            if not (key == 'image'):
                chunk[key] = []
        
        video_stream = [start_ffmpeg_writer(arglist, os.path.join(data_dir, f"video_{task_id}_cam_{ncam}.mp4")) 
                    for ncam in range(arglist.num_cams)]
        
        buffer = [{key: [] for key in keys} for env_id in range(arglist.num_envs)]
        
        o, info = env.reset(seed=arglist.seed)
        while True:
            a = np.array([np.clip(expert_policy.get_action(o_),-1.0,1.0) for o_ in o['raw']])                 
            o_1, r, terminated, truncated, info = env.step(a)
            success = info['success'].copy().astype(bool)
            done = np.logical_or(np.logical_or(terminated, truncated), success)
            o = o_1
            for env_id in range(arglist.num_envs):
                for key in keys:
                    if key in ['proprio', 'image', 'raw']:
                        buffer[env_id][key].append(o[key][env_id])
                    elif key == 'action':
                         buffer[env_id][key].append(a[env_id].astype(np.float32))
                    elif key == 'success':
                         buffer[env_id][key].append(success[env_id])

            if np.any(done):
                for env_id in range(arglist.num_envs):
                    if done[env_id]:
                        episodes += 1
                        if success[env_id]:
                            ep_len = len(buffer[env_id]['proprio'])
                            buffer[env_id]['frame_index'] = np.arange(ep_len, dtype=np.int64)
                            buffer[env_id]['task_id'] = task_id*np.ones(ep_len, dtype=np.int64)
                            buffer[env_id]['episode_index'] = successful*np.ones(ep_len, dtype=np.int64)
                            for key in ['proprio', 'image', 'action', 'success', 'raw']:
                                buffer[env_id][key] = np.array(buffer[env_id][key])
                            
                            # Add episode data to chunk and video stream
                            for key in chunk:
                                chunk[key].append(buffer[env_id][key])
                            
                            for ncam in range(arglist.num_cams):
                                video_stream[ncam].stdin.write(np.array(buffer[env_id]['image'])[:,ncam].tobytes())

                            successful += 1
                            
                            if successful == required_episodes:
                                break
                        
                        buffer[env_id] = {key: [] for key in keys}

                if successful == required_episodes:
                    break

                o_reset, info_reset = env.reset(options={"reset_mask": done})
                for key in o.keys():
                    o[key][done] = o_reset[key][done]

        # Save chunk
        for key in chunk:
            chunk[key] = np.concatenate(chunk[key]).tolist()
        ds = datasets.Dataset.from_dict(chunk)
        ds.to_parquet(os.path.join(data_dir, f"chunk_{task_id}.parquet"))

        for p in video_stream:
            stdout, stderr = p.communicate()

        t2 = time.time()
        env.close()
        print(f"Time taken: {t2-t1:.2f} seconds for {episodes} episodes.")
        print(f"Success rate: {successful/episodes} ")
        print("")


class MetaworldRawDataset(torch.utils.data.Dataset):
    def __init__(self, arglist):
        super().__init__()

        # data_dir = os.path.join("./metaworld/data/raw", arglist.expt)
        data_dir = os.path.join("/content/metaworld/raw", arglist.expt)
        parquet_files = [os.path.join(data_dir, f"chunk_{task_id}.parquet") for task_id in range(TASKS)]
        
        assert parquet_files, f"No parquet files found in {data_dir}"

        ds = datasets.concatenate_datasets(
            [datasets.load_dataset("parquet", data_files=p, split="train") for p in parquet_files]
        )

        self.proprio     = np.array(ds["proprio"],       dtype=np.float32)
        # self.raw         = np.array(ds["raw"],           dtype=np.float32)
        self.action      = np.array(ds["action"],        dtype=np.float32)
        self.success     = np.array(ds["success"],       dtype=bool)
        self.task_ids    = np.array(ds["task_id"],       dtype=np.int64)
        self.frame_index = np.array(ds["frame_index"],   dtype=np.int64)
        ep_local         = np.array(ds["episode_index"], dtype=np.int64)

        # --- episode boundaries ---
        ep_keys = np.stack([self.task_ids, ep_local], axis=1)
        _, first_occurrence = np.unique(ep_keys, axis=0, return_index=True)
        first_occurrence.sort()
        self.ep_from = first_occurrence
        self.ep_to   = np.append(first_occurrence[1:], len(self.action))

        self.num_samples = len(self.action)

        # --- precompute absolute frame index into each task's mp4 ---
        self.video_frame_idx = np.empty(self.num_samples, dtype=np.int64)
        for ep_i, (start, end) in enumerate(zip(self.ep_from, self.ep_to)):
            tid        = self.task_ids[start]
            cum_offset = int((self.task_ids[:start] == tid).sum())
            self.video_frame_idx[start:end] = cum_offset + np.arange(end - start)

        # --- video paths ---
        unique_task_ids = np.unique(self.task_ids)
        self.video_paths = {}
        for tid in unique_task_ids:
            for ncam in range(arglist.num_cams):
                path = os.path.join(data_dir, f"video_{int(tid)}_cam_{ncam}.mp4")
                assert os.path.exists(path), f"Missing video: {path}"
                self.video_paths[(int(tid), ncam)] = path

        self.arglist = arglist

        print(f"[CustomDataset] samples={self.num_samples}, episodes={len(self.ep_from)}")

    def _get_decoder(self, task_id, cam_id):
        if not hasattr(self, '_decoder_cache'):
            self._decoder_cache = {}
        key = (task_id, cam_id)
        if key not in self._decoder_cache:
            self._decoder_cache[key] = VideoDecoder(self.video_paths[key], device="cpu")
        return self._decoder_cache[key]

    def _read_frame(self, task_id, cam_id, abs_frame_idx):
        return self._get_decoder(task_id, cam_id).get_frames_at(indices=[abs_frame_idx]).data[0] # uint8 (C, H, W)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        tid   = int(self.task_ids[idx])
        abs_f = int(self.video_frame_idx[idx])
        cam_frames = [self._read_frame(tid, cam, abs_f)
                      for cam in range(self.arglist.num_cams)]
        images = torch.stack(cam_frames, dim=0)   # (num_cams, C, H, W)
        return images

def preprocess():
    data_dir = "/content/metaworld/processed" # os.path.join(./metaworld/data/processed, arglist.expt)
    arglist = parse_args()
    np.random.seed(arglist.seed)
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(arglist.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = MetaworldRawDataset(arglist)
    os.makedirs(data_dir, exist_ok=True) 
    new_data = {}

    image_embedding = zarr.create_array(
        store=os.path.join(data_dir, "image_embedding.zarr"),
        shape=(0, 2, 50, 768),
        chunks=(1024, 2, 50, 768),
        dtype="float16",
        overwrite=True
    )
    
    from src.model import CLIP
    clip = CLIP(arglist)  

    text = [get_task_details(task_id)[1] for task_id in range(TASKS)]
    features = clip.encode_text(text)
    new_data['text_embedding'] = features.cpu().numpy().astype(np.float32)
    print("Done text", new_data['text_embedding'].shape)

    if torch.cuda.is_available():
        num_workers=2
        pin_memory=True
    else:
        num_workers=0
        pin_memory=False
    data_loader = torch.utils.data.DataLoader(dataset, batch_size=1024, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    for image in tqdm(data_loader):
        batch_size = image.size(0)
        batch_image = image.reshape((-1, 3, 224, 224))
        features = clip.encode_images(batch_image).cpu().numpy().astype(np.float16).reshape((batch_size, 2, 50, 768))
        image_embedding.append(features, axis=0)

    print("Done image")

    new_data['proprio'] = dataset.proprio
    # new_data['raw'] = dataset.raw
    new_data['task_ids'] = dataset.task_ids
    new_data['action'] = dataset.action
    new_data['ep_from'] = dataset.ep_from
    new_data['ep_to'] = dataset.ep_to
    new_data['num_samples'] = dataset.num_samples
   
    np.savez_compressed(os.path.join(data_dir, "train.npz"), **new_data)

def simple_check():
    arglist = parse_args()

    np.random.seed(arglist.seed)
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(arglist.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = "/content/metaworld/processed" if torch.cuda.is_available() else "./metaworld/data/processed"
    data = np.load(os.path.join(data_dir, "train.npz"), allow_pickle=True)
    for key in data:
        value = data[key]
        print(f"  {key}: dtype: {value.dtype} shape: {value.shape} ")
    
    image_embedding = zarr.open(os.path.join(data_dir, "image_embedding.zarr"), mode="r")
    print(image_embedding.info)

    # from src.train import ProcessedDataset, Sampler

    # dataset = ProcessedDataset(arglist, "train")
    # sampler = Sampler(arglist, dataset)
    # stats = get_stats(dataset, sampler)
    # data_loader = torch.utils.data.DataLoader(dataset, batch_size=32, sampler=sampler)
    # print(f"Samples in dataset: {dataset.__len__()}, after windowing: {sampler.__len__()}")

    # O, A = next(iter(data_loader))
    # for key in O:
    #     print(key, O[key].size(),O[key].dtype)
    # print("action", A.size(), A.dtype)

    # for O, A in tqdm(data_loader):
    #     pass

    # from src.model import FlowMatchingModel
    # model = FlowMatchingModel(arglist, stats)
    # loss = model.loss(O, A)
    # print("loss", loss, loss.dtype)

    # print("Done")

class MetaworldProcessedDataset(torch.utils.data.Dataset):
    """
    dataset['proprio']: N, 4
    dataset['image']: N, 2, 224, 224, 4
    dataset['text']: N, 512
    dataset['action']: N, 4
    """
    def __init__(self, arglist, mode):
        super().__init__()

        self.arglist = arglist

        data_dir = "/content/metaworld/processed" if torch.cuda.is_available() else "./data/metaworld/processed"
        
        with np.load(os.path.join(data_dir, mode+".npz"), allow_pickle=True) as dataset:
            self.proprio = dataset['proprio']  # dataset['raw']

            self.task_ids = dataset['task_ids']
            self.action = dataset['action']
            
            self.ep_from = dataset['ep_from']
            self.ep_to = dataset['ep_to']
            self.num_samples = dataset['num_samples']

            self.text_embedding = dataset['text_embedding']

        # self.image_embedding = zarr.open(os.path.join(data_dir, "image_embedding.zarr"), mode="r")[:] #

        self.image_embedding = np.memmap(
            os.path.join(data_dir, "image_embedding.bin"), 
            dtype=np.float16, 
            mode='r', 
            shape=(186211, 2, 50, 768)
            # shape=(39065, 2, 50, 768)
        )

        self.future_window = np.arange(arglist.T_pred)
        
    def __len__(self):
        return self.num_samples

    def get_tensor(self, x, dtype=torch.float32):
        return torch.tensor(x).to(dtype=dtype)

    def __getitem__(self, idx):
        o = {'proprio': self.get_tensor(self.proprio[idx]).unsqueeze(0),
            'image_embedding': self.get_tensor(self.image_embedding[idx]),
            'text_embedding': self.get_tensor(self.text_embedding[self.task_ids[idx]]).unsqueeze(0)
            }
        
        future_indices = [idx + d for d in self.future_window]
        a = self.get_tensor(self.action[future_indices])
        
        return o, a

class MetaworldSampler(torch.utils.data.Sampler):
    def __init__(self, arglist, dataset):
        super().__init__()
        ep_from = dataset.ep_from
        ep_to = dataset.ep_to
        task_ids = dataset.task_ids

        valid_indices = []
        for start, end in zip(ep_from, ep_to):
            valid_start = start
            valid_end = end - arglist.T_pred + 1

            # # when using a subset
            # tid = task_ids[start]
            # condition = (valid_end > valid_start) and tid in [2,6,9] #metaworld

            # when using the full dataset
            condition = (valid_end > valid_start)

            if condition:
                valid_indices.extend(range(valid_start, valid_end))
                
        self.valid_indices = np.array(valid_indices, dtype=np.int64)

    def __iter__(self):
        indices = self.valid_indices.copy()
        np.random.shuffle(indices)
        return iter(indices.tolist())

    def __len__(self):
        return len(self.valid_indices)

def get_metaworld_stats(dataset, sampler):
    proprio = dataset.proprio[sampler.valid_indices]
    action = dataset.action[sampler.valid_indices]
    stats = {'proprio_mean': np.mean(proprio,axis=0),
            'proprio_std': np.std(proprio,axis=0) + 1e-6,   
            'action_mean': np.mean(action,axis=0),
            'action_std': np.std(action,axis=0) + 1e-6}
    return stats
    
if __name__ == '__main__':
    create_raw_dataset()
    preprocess()
    simple_check()