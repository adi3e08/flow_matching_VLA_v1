# flow_matching_VLA_v1
This repo contains a flow-matching based vision-language-action model for robotic manipulation. I am working with the Meta-world benchmark. I used pretrained CLIP to process vision and language data. I used a diffusion transformer backbone to process noisy action sequences and proprioception data. I achieved 86.4% average success rate on Meta-World.

## Requirements
- Python
- Numpy
- Pytorch
- Tensorboard
- Zarr
- Gymnasium
- Metaworld

## Usage
First, generate data for Meta-World,

    python -m src/metaworld_dataset 

Then train Flow Matching VLA on Meta-world,

    python -m src/train

Next, evaluate Flow Matching VLA on Meta-world,

    python -m src/eval

## More information
- [Project Webpage](https://adi3e08.github.io/research/vla_v1)
