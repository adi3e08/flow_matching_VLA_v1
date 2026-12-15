import os
import numpy as np
import math
import torch
import torch.nn as nn
from transformers import CLIPModel, CLIPProcessor, AutoProcessor, AutoModelForImageTextToText

class CLIP:
    def __init__(self, arglist):
        self.arglist = arglist
        self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.eval().to(self.device)
        for param in self.model.parameters():
            param.requires_grad = False

    def encode_images(self, images):
        """
        images: (N, H, W, C) or (N, C, H, W) uint8 numpy / torch array
        returns: (N, 50, 768) float32 torch tensor
        """
        inputs = self.processor(images=images, return_tensors="pt", do_resize=True, do_center_crop=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model.vision_model(**inputs)

        return outputs.last_hidden_state

    def encode_text(self, text):
        """
        text: N, string
        returns: (N, 512,) float32 torch tensor
        """
        inputs = self.processor(text=text, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model.text_model(**inputs)

        return outputs.pooler_output

class CameraTokenReducer(nn.Module):
    def __init__(self, input_dim=768, output_dim=512):
        super().__init__()
        self.pre_norm = nn.LayerNorm(input_dim)
        
        # 2. Pixel Unshuffle downscales spatial grid by 2, multiplies channels by 4
        self.pixel_unshuffle = nn.PixelUnshuffle(downscale_factor=2)
        unshuffled_dim = input_dim * 4 # 768 * 4 = 3072
        
        # 3. Project the massive 3072 feature space back down to 768
        self.proj = nn.Linear(unshuffled_dim, output_dim)

    def forward(self, tokens):
        batch_size = tokens.size(0)
        x = self.pre_norm(tokens) # (B, 49, 768)
        
        # Step 2: Reshape sequence to 2D spatial grid
        x = x.transpose(1, 2).view(batch_size, 768, 7, 7)
        
        # Step 3: Pad spatial grid from 7x7 to 8x8 
        x_padded = nn.functional.pad(x, (0, 1, 0, 1), mode='constant', value=0)
        
        # Step 4: Run Pixel Unshuffle -> (B, 3072, 4, 4)
        x_unshuffled = self.pixel_unshuffle(x_padded)
        
        # Step 5: Flatten back to sequence -> (B, 16, 3072)
        x_flat = x_unshuffled.flatten(2).transpose(1, 2)
        
        # Step 6: Project and perform final normalization -> (B, 16, output_dim)
        out_tokens = self.proj(x_flat)
        
        return out_tokens

class ObservationEncoder(nn.Module):
    def __init__(self, arglist, dropout=0.0):
        super().__init__()
        self.arglist = arglist
        self.num_modalities = 2
        self.num_cams = 2
        
        self.proprio_projection = nn.Linear(arglist.d_proprio, arglist.d_model)
        self.image_projection = CameraTokenReducer(input_dim=768, output_dim=arglist.d_model)
        self.text_projection = nn.Linear(512, arglist.d_model)

        self.input_position_encoding = nn.Parameter(torch.empty(1, self.num_modalities, arglist.d_model).normal_(std=0.02))
        self.camera_view_encoding = nn.Parameter(torch.empty(1, self.num_cams, arglist.d_model).normal_(std=0.02))

        self.input_layer_norm = nn.LayerNorm(arglist.d_model)
                
        self.initialize_weights()

    def initialize_weights(self):
        # Initialize linear layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        self.apply(_basic_init)

        nn.init.normal_(self.proprio_projection.weight, std=0.02)
        nn.init.zeros_(self.proprio_projection.bias)

    def forward(self, O):
        """
        O['proprio']: B, 1, d_proprio
        O['image_embedding']: B, 2, 50, 768
        O['text_embedding']: B, 1, 512
        """        
        cam1_tokens = O['image_embedding'][:,0,1:]
        cam2_tokens = O['image_embedding'][:,1,1:]
        image_token_1 = self.image_projection(cam1_tokens) + self.input_position_encoding[:,1:2] + self.camera_view_encoding[:,0:1] # (B, 1, d_model)
        image_token_2 = self.image_projection(cam2_tokens) + self.input_position_encoding[:,1:2] + self.camera_view_encoding[:,1:2] # (B, 1, d_model)
        
        text_token = self.text_projection(O['text_embedding']) + self.input_position_encoding[:,0:1] # (B, 1, d_model)

        input_vl_tokens = torch.cat([text_token, image_token_1, image_token_2], dim=1) # (B, 2, d_model)
        output_vl_tokens = self.input_layer_norm(input_vl_tokens) 

        proprio_token = self.proprio_projection(O['proprio'])  # (B, 1, d_model)
        obs_tokens = torch.cat([proprio_token, output_vl_tokens], dim=1)

        return obs_tokens

class DiffusionTransformerBlock(nn.Module):
    """DiT-style transformer block with AdaLN-Zero."""

    def __init__(self, arglist, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(arglist.d_model, elementwise_affine=False, eps=1e-6)
        self.self_attn = nn.MultiheadAttention(arglist.d_model, num_heads=arglist.nhead, dropout=dropout, batch_first=True)
        # self.dropout1 = nn.Dropout(dropout)
        
        self.norm2 = nn.LayerNorm(arglist.d_model, elementwise_affine=False, eps=1e-6)
        self.cross_attn = nn.MultiheadAttention(arglist.d_model, num_heads=arglist.nhead, dropout=dropout, batch_first=True)
        # self.dropout2 = nn.Dropout(dropout)
        
        self.norm3 = nn.LayerNorm(arglist.d_model, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(arglist.d_model, arglist.d_model * 4),
                                 nn.GELU(approximate="tanh"),
                                 nn.Linear(arglist.d_model * 4, arglist.d_model))
        # self.dropout3 = nn.Dropout(dropout)

        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(arglist.d_model, 9 * arglist.d_model, bias=True))

    def modulate(self, x, shift, scale):
        """Modulate input with shift and scale for AdaLN-Zero."""
        return x * (1 + scale) + shift

    def forward(self, obs_tokens, action_tokens, time_token):
        """
        obs_tokens: (B, 4, d_model)
        action_tokens: (B, T_pred, d_model)
        time_token: (B, 1, d_model)
        """
        x = action_tokens
        proprio_token = obs_tokens[:,:1,:]
        vl_tokens = obs_tokens[:,1:,:]
        cond = proprio_token + time_token

        shift_sa, scale_sa, gate_sa, shift_ca, scale_ca, gate_ca, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(cond).chunk(9, dim=-1)

        self_attn_input = self.modulate(self.norm1(x), shift_sa, scale_sa)
        self_attn_out = self.self_attn(self_attn_input, self_attn_input, self_attn_input, need_weights=False)[0]
        x = x + gate_sa * self_attn_out

        cross_attn_input = self.modulate(self.norm2(x), shift_ca, scale_ca)
        cross_attn_out = self.cross_attn(cross_attn_input, vl_tokens, vl_tokens, need_weights=False)[0]
        x = x + gate_ca * cross_attn_out

        mlp_input = self.modulate(self.norm3(x), shift_mlp, scale_mlp)
        mlp_out = self.mlp(mlp_input)
        x = x + gate_mlp * mlp_out

        return x

class FinalLayer(nn.Module):
    """
    The final layer of DiT.
    """
    def __init__(self, arglist):
        super().__init__()
        self.norm_final = nn.LayerNorm(arglist.d_model, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(arglist.d_model, arglist.d_act, bias=True)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(arglist.d_model, 2 * arglist.d_model, bias=True))

    def modulate(self, x, shift, scale):
        return x * (1 + scale) + shift

    def forward(self, obs_tokens, action_tokens, time_token):
        proprio_token = obs_tokens[:,:1,:]
        cond = proprio_token + time_token
        shift, scale = self.adaLN_modulation(cond).chunk(2, dim=-1)
        x = self.modulate(self.norm_final(action_tokens), shift, scale)
        return self.linear(x)

class SinusoidalTimeEmbedding(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, arglist, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, arglist.d_model, bias=True),
            nn.SiLU(),
            nn.Linear(arglist.d_model, arglist.d_model, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, tau):
        t = (tau * 1000.0).flatten()
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb.unsqueeze(1)

class ActionDecoder(nn.Module):
    def __init__(self, arglist):
        super().__init__()
        self.arglist = arglist
        self.time_encoder = SinusoidalTimeEmbedding(arglist)
        self.input_projection = nn.Linear(arglist.d_act, arglist.d_model)
        self.input_position_encoding = nn.Parameter(torch.empty(1, arglist.T_pred, arglist.d_model).normal_(std=0.02))
        self.dit_blocks = nn.ModuleList([DiffusionTransformerBlock(arglist) for _ in range(arglist.num_layers)])
        self.final_layer = FinalLayer(arglist)
        self.initialize_weights()

    def initialize_weights(self):
        # Initialize linear layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        self.apply(_basic_init)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.time_encoder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.time_encoder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in DiT blocks:
        for dit_block in self.dit_blocks:
            nn.init.zeros_(dit_block.adaLN_modulation[-1].weight)
            nn.init.zeros_(dit_block.adaLN_modulation[-1].bias)

        # Zero-out output layers:
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_layer.linear.weight)
        nn.init.zeros_(self.final_layer.linear.bias)

    def forward(self, obs_tokens, A, tau):
        """
        obs_tokens: B, 4, d_model
        A: B, T_pred, d_act
        tau: B, 1, 1
        """          
        action_tokens = self.input_projection(A) + self.input_position_encoding # (B, T_pred, d_model)
        time_token = self.time_encoder(tau) # (B, 1, d_model)

        for dit_block in self.dit_blocks:
            action_tokens = dit_block(obs_tokens, action_tokens, time_token)
   
        return self.final_layer(obs_tokens, action_tokens, time_token)  # (B, T_pred, d_act)

class FlowMatchingPolicy(nn.Module):
    def __init__(self, arglist, stats=None):
        super().__init__()
        self.arglist = arglist
        self.obs_encoder = ObservationEncoder(arglist)
        self.vector_field = ActionDecoder(arglist)
        if stats:
            for k,v in stats.items():
                self.register_buffer(k, self.get_tensor(v))
        else:
            for k in ['proprio_mean', 'proprio_std']:
                self.register_buffer(k, torch.zeros(arglist.d_proprio))
            for k in ['action_mean', 'action_std']:
                self.register_buffer(k, torch.zeros(arglist.d_act))

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.text_embedding = None
        
    def normalize(self, x, mean=None, std=None):
        if self.arglist.normalize:
            return (x - mean) / (std+1e-6)
        else:
            return x

    def unnormalize(self, x, mean=None, std=None):
        if self.arglist.normalize:
            return x * std + mean
        else:
            return x

    def get_tensor(self, x, dtype=torch.float32):
        return torch.from_numpy(x).to(dtype=dtype, device=self.device)
    
    def loss(self, O, A):
        O['proprio'] = self.normalize(O['proprio'], self.proprio_mean, self.proprio_std)
        A = self.normalize(A, self.action_mean, self.action_std)
        eps = torch.randn_like(A)
        tau = torch.rand_like(A[:,:1,:1])
        A_noisy = tau * A + (1-tau) * eps
        obs_tokens = self.obs_encoder(O)
        out = self.vector_field(obs_tokens, A_noisy, tau)
        return nn.functional.mse_loss(out, A - eps)

    def rk1(self, obs_tokens, A, tau, h):
        k1 = self.vector_field(obs_tokens, A, tau)
        return A + h * k1

    def rk2(self, obs_tokens, A, tau, h): # Ralston's method
        k1 = self.vector_field(obs_tokens, A, tau)
        k2 = self.vector_field(obs_tokens, A + h * k1, tau + h)
        alpha = 2.0/3.0 
        return A + h * ((1.0 - 1.0/(2.0*alpha))*k1 + (1.0/(2.0*alpha))*k2)

    @torch.no_grad()
    def warmup(self, text, clip):
        text_embedding = clip.encode_text([text])
        if not self.arglist.vectorize:
            self.text_embedding = text_embedding
        else:
            self.text_embedding = text_embedding.repeat(self.arglist.num_envs,1,1)

    @torch.no_grad()
    def sample(self, o, clip):
        
        # Construct observation tensor
        O = {}
        if not self.arglist.vectorize:
            batch_size = 1
            O['proprio'] = self.normalize(self.get_tensor(o['proprio']), self.proprio_mean, self.proprio_std).unsqueeze(0).unsqueeze(0).to(self.device)
            O['image_embedding'] = clip.encode_images(o['image'].reshape((-1, self.arglist.image_height, self.arglist.image_width, 3))).reshape((batch_size, 2, 50, 768))
            O['text_embedding'] = self.text_embedding

        else:
            batch_size = self.arglist.num_envs
            O['proprio'] = self.normalize(self.get_tensor(o['proprio']), self.proprio_mean, self.proprio_std).unsqueeze(1).to(self.device)
            O['image_embedding'] = clip.encode_images(o['image'].reshape((-1, self.arglist.image_height, self.arglist.image_width, 3))).reshape((batch_size, 2, 50, 768))
            O['text_embedding'] = self.text_embedding
        
        h = 1 / self.arglist.T_flow
        
        tau = torch.zeros(batch_size, 1, 1, device=self.device)
        A = torch.randn(batch_size, self.arglist.T_pred, self.arglist.d_act, device=self.device)
        with torch.no_grad():
            obs_tokens = self.obs_encoder(O)
            for i in range(self.arglist.T_flow):
                A = self.rk1(obs_tokens, A, tau, h)
                tau = tau + h
        a = A[:,:self.arglist.T_act]
        a = self.unnormalize(a, self.action_mean, self.action_std).cpu().numpy()

        if not self.arglist.vectorize:
            return a[0]

        else:
            return np.transpose(a, (1, 0, 2))