import os
import click
import dnnlib
import legacy
import numpy as np
import PIL.Image
import torch

def generate_image_from_w(G, w_vector, device):
    with torch.no_grad():
        w_tensor = torch.from_numpy(w_vector).to(device) if isinstance(w_vector, np.ndarray) else w_vector.to(device)
        if w_tensor.ndim == 2: w_tensor = w_tensor.unsqueeze(0)
            
        synth_image = G.synthesis(w_tensor, noise_mode='const')
        synth_image = (synth_image + 1) * (255 / 2)
        synth_image = synth_image.permute(0, 2, 3, 1).clamp(0, 255).to(torch.uint8)[0]
        return PIL.Image.fromarray(synth_image.cpu().numpy(), 'RGB')

@click.command()
@click.option('--network', 'network_pkl', default='models/ffhq.pkl')
@click.option('--w1', required=True, help='Path to first .npz vector')
@click.option('--w2', required=True, help='Path to second .npz vector')
@click.option('--outdir', default='mix_analysis')
def main(network_pkl, w1, w2, outdir):
    os.makedirs(outdir, exist_ok=True)
    device = torch.device('cuda')

    print(f'Loading networks...')
    with dnnlib.util.open_url(network_pkl) as fp:
        G = legacy.load_network_pkl(fp)['G_ema'].requires_grad_(False).to(device)

    vec1 = np.load(w1)['w']
    vec2 = np.load(w2)['w']

    mixing_configs = {
        'coarse_from_w2': (0, 6),
        'middle_from_w2': (6, 12),
        'fine_from_w2': (12, 18)
    }

    print('Generating mixed images...')
    for name, (start, end) in mixing_configs.items():
        w_mix = np.copy(vec1)
        w_mix[:, start:end, :] = vec2[:, start:end, :]
        
        img = generate_image_from_w(G, w_mix, device)
        img.save(f'{outdir}/mix_{name}.png')
        print(f'Saved mix_{name}.png')

    print(f'Done! Check "{outdir}" folder.')

if __name__ == '__main__':
    main()