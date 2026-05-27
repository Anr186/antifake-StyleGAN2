import os
import click
import dnnlib
import legacy
import numpy as np
import PIL.Image
import torch

def generate_image_from_w(G, w_vector, device):
    """Генерация PIL изображения из латентного вектора W"""
    with torch.no_grad():
        w_tensor = torch.from_numpy(w_vector).to(device) if isinstance(w_vector, np.ndarray) else w_vector.to(device)
        if w_tensor.ndim == 2: w_tensor = w_tensor.unsqueeze(0)
            
        synth_image = G.synthesis(w_tensor, noise_mode='const')
        synth_image = (synth_image + 1) * (255 / 2)
        synth_image = synth_image.permute(0, 2, 3, 1).clamp(0, 255).to(torch.uint8)[0]
        return PIL.Image.fromarray(synth_image.cpu().numpy(), 'RGB')

@click.command()
@click.option('--network', 'network_pkl', default='models/ffhq.pkl', help='Network pickle filename')
@click.option('--my-w', 'my_w_path', required=True, help='Path to first vector .npz')
@click.option('--second-w', 'second_w_path', required=True, help='Path to second vector .npz')
@click.option('--smile-dir', default='directions/smile.npy', help='Path to smile direction vector')
@click.option('--outdir', default='out_analysis', help='Where to save the output images')
def main(network_pkl, my_w_path, second_w_path, smile_dir, outdir):
    os.makedirs(outdir, exist_ok=True)
    device = torch.device('cuda')

    # 1. Загрузка сети
    print(f'Loading networks from "{network_pkl}"...')
    with dnnlib.util.open_url(network_pkl) as fp:
        G = legacy.load_network_pkl(fp)['G_ema'].requires_grad_(False).to(device)

    w1 = np.load(my_w_path)['w']
    w2 = np.load(second_w_path)['w']
    
    generate_image_from_w(G, w1, device).save(f'{outdir}/source1.png')
    generate_image_from_w(G, w2, device).save(f'{outdir}/source2.png')

    print('Experiment 1: Arithmetic mean...')
    w_mean = (w1 + w2) / 2.0
    generate_image_from_w(G, w_mean, device).save(f'{outdir}/01_mean.png')

    print('Experiment 2: Interpolation (0% → 100%)...')
    for alpha in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        percent = int(alpha * 100)
        w_interp = w1 * (1.0 - alpha) + w2 * alpha
        generate_image_from_w(G, w_interp, device).save(f'{outdir}/02_interp_{percent:03d}percent.png')
        print(f'  Generated: {percent}%')

    print('Experiment 3: Exaggeration...')
    w_extra = w1 + 0.5 * (w1 - w2)
    generate_image_from_w(G, w_extra, device).save(f'{outdir}/03_exaggerated.png')

    if os.path.exists(smile_dir):
        print('Experiment 4: Smile shift...')
        direction = np.load(smile_dir)
        direction_tensor = torch.from_numpy(direction).to(device)
        if direction_tensor.ndim == 1: direction_tensor = direction_tensor.view(1, 1, 512)
        
        w1_tensor = torch.from_numpy(w1).to(device)
        w_smile = w1_tensor + 3.0 * direction_tensor
        generate_image_from_w(G, w_smile, device).save(f'{outdir}/04_smile.png')

    print('Experiment 5: Style Mixing...')
    w_mix = np.copy(w1)
    w_mix[:, 5:18, :] = w2[:, 5:18, :]
    generate_image_from_w(G, w_mix, device).save(f'{outdir}/05_mixed.png')

    print(f'Done! Files saved to "{outdir}"')

if __name__ == '__main__':
    main()