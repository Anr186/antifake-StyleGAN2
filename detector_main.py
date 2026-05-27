import torch
import numpy as np
import dnnlib
import legacy
import cv2
from PIL import Image

def get_anomaly_score(w_new, G):
    w_avg = G.mapping.w_avg.reshape(1, 1, 512)
    return torch.norm(w_new - w_avg).item()

def main():
    device = torch.device('cuda')
    with dnnlib.util.open_url('models/ffhq.pkl') as fp:
        G = legacy.load_network_pkl(fp)['G_ema'].requires_grad_(False).to(device)
    
    w_base = torch.from_numpy(np.load('out/person2_w.npz')['w']).to(device).view(1, 18, 512)
    direction = torch.from_numpy(np.load('directions/stylegan_ffhq_smile_w_boundary.npy')).to(device).view(1, 1, 512)
    
    strength = 8.0
    w_new = w_base + (strength * direction)
    
    score = get_anomaly_score(w_new, G)
    print(f"Латентный индекс аномалии: {score:.2f}")
    
    img = G.synthesis(w_new, noise_mode='const')
    img = (img + 1) * (255 / 2)
    img = img.permute(0, 2, 3, 1).clamp(0, 255).to(torch.uint8)[0].cpu().numpy()
    cv2.imwrite('test_image.png', cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    
    f = np.fft.fft2(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))
    fshift = np.fft.fftshift(f)
    if np.std(np.abs(fshift)) > 1000: 
        print("Частотный анализ: Обнаружены артефакты GAN.")

if __name__ == '__main__':
    main()