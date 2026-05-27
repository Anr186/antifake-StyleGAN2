import os
import torch
import numpy as np
import dnnlib
import legacy
from PIL import Image

def generate_image_from_w(G, w_vector, device):
    """Генерация PIL изображения из латентного вектора W"""
    with torch.no_grad():
        w_tensor = torch.from_numpy(w_vector).to(device)
        if w_tensor.ndim == 2:
            w_tensor = w_tensor.unsqueeze(0)
        
        synth_image = G.synthesis(w_tensor, noise_mode='const')
        synth_image = (synth_image + 1) * (255 / 2)
        synth_image = synth_image.permute(0, 2, 3, 1).clamp(0, 255).to(torch.uint8)[0]
        return Image.fromarray(synth_image.cpu().numpy(), 'RGB')

def main():
    # Настройки
    num_faces = 2000
    outdir = 'out_500_faces'
    network_pkl = 'models/ffhq.pkl'
    device = torch.device('cuda')
    
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(f'{outdir}/images', exist_ok=True)
    os.makedirs(f'{outdir}/vectors', exist_ok=True)
    
    print(f'Loading networks from "{network_pkl}"...')
    with dnnlib.util.open_url(network_pkl) as fp:
        G = legacy.load_network_pkl(fp)['G_ema'].requires_grad_(False).to(device)
    
    print(f'Generating {num_faces} faces...')
    
    for i in range(num_faces):
        z = torch.randn([1, G.z_dim], device=device)
        
        w = G.mapping(z, None).cpu().numpy()
        
        np.savez(f'{outdir}/vectors/face_{i:03d}_w.npz', w=w)
        
        img = generate_image_from_w(G, w, device)
        img.save(f'{outdir}/images/face_{i:03d}.png')
        
        if (i + 1) % 10 == 0:
            print(f'  Generated {i+1}/{num_faces} faces')
    
    print(f'   Images saved to: {outdir}/images/')
    print(f'   Vectors saved to: {outdir}/vectors/')

if __name__ == '__main__':
    main()