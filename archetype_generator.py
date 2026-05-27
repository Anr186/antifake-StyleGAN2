import os
import torch
import numpy as np
import click
import dnnlib
import legacy
from PIL import Image

def generate_image(G, w_tensor, device):
    with torch.no_grad():
        # w_tensor должен быть [1, 18, 512]
        img = G.synthesis(w_tensor, noise_mode='const')
        img = (img + 1) * (255 / 2)
        img = img.permute(0, 2, 3, 1).clamp(0, 255).to(torch.uint8)[0]
        return Image.fromarray(img.cpu().numpy(), 'RGB')

@click.command()
@click.option('--w-path', required=True, help='Путь к файлу .npz')
@click.option('--archetype', type=click.Choice(['strict', 'kind']), required=True)
def main(w_path, archetype):
    device = torch.device('cuda')
    
    print('Загрузка сети...')
    with dnnlib.util.open_url('models/ffhq.pkl') as fp:
        G = legacy.load_network_pkl(fp)['G_ema'].requires_grad_(False).to(device)

    data = np.load(w_path)
    w_base = torch.from_numpy(data['w']).to(device)
    
    if w_base.ndim == 2:
        w_base = w_base.unsqueeze(0)

    def get_dir(name, scale):
        path = f'directions/stylegan_ffhq_{name}_w_boundary.npy'
        if not os.path.exists(path):
            print(f"ВНИМАНИЕ: Файл {path} не найден!")
            return 0
        vec = np.load(path)
        return torch.from_numpy(vec).to(device).reshape(1, 1, 512) * scale

    if archetype == 'strict':
        direction = get_dir('age', 10.0) + get_dir('eyeglasses', 5.0) - get_dir('smile', 10.0)
    elif archetype == 'kind':
        direction = get_dir('age', -5.0) + get_dir('smile', 15.0)

    w_new = w_base + direction
    
    img = generate_image(G, w_new, device)
    out_name = f'result_{archetype}.png'
    img.save(out_name)
    print(f'Готово! Сохранено как {out_name}')

if __name__ == '__main__':
    main()