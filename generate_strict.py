import os
import torch
import numpy as np
import dnnlib
import legacy
from PIL import Image

def generate_image(G, w_tensor, device):
    with torch.no_grad():
        img = G.synthesis(w_tensor, noise_mode='const')
        img = (img + 1) * (255 / 2)
        img = img.permute(0, 2, 3, 1).clamp(0, 255).to(torch.uint8)[0]
        return Image.fromarray(img.cpu().numpy(), 'RGB')

def load_boundary(name, device):
    path = f'directions/stylegan_ffhq_{name}_w_boundary.npy'
    vec = np.load(path)
    return torch.from_numpy(vec).to(device).reshape(1, 1, 512)

def main():
    w_path = 'out_65/p1.npz' 
    device = torch.device('cuda')
    
    print('Загрузка сети...')
    with dnnlib.util.open_url('models/ffhq.pkl') as fp:
        G = legacy.load_network_pkl(fp)['G_ema'].requires_grad_(False).to(device)

    w_base = torch.from_numpy(np.load(w_path)['w']).to(device).view(1, 18, 512)
    
    age = load_boundary('age', device)
    glasses = load_boundary('eyeglasses', device)
    smile = load_boundary('smile', device)
    
    strengths = [5.0, 10.0, 15.0, 20.0, 25.0]
    
    print('Генерация вариантов строгости...')
    for s in strengths:
        direction = (-1 * s * age) + (2.0 * s * smile)
        w_new = w_base + direction
        
        img = generate_image(G, w_new, device)
        filename = f'strict_level_{int(s)}.png'
        img.save(filename)
        print(f'Сохранено: {filename}')

if __name__ == '__main__':
    main()