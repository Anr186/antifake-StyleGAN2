import torch
import numpy as np
import dnnlib
import legacy
from PIL import Image

def generate_image(G, w_tensor, device):
    with torch.no_grad():
        w_tensor = w_tensor.view(1, 18, 512)
        img = G.synthesis(w_tensor, noise_mode='const')
        img = (img + 1) * (255 / 2)
        img = img.permute(0, 2, 3, 1).clamp(0, 255).to(torch.uint8)[0]
        return Image.fromarray(img.cpu().numpy(), 'RGB')

def check_anomaly_advanced(w_new, G, device):
    w_avg = G.mapping.w_avg.reshape(1, 1, 512)
    distance = torch.norm(w_new - w_avg)
    
    is_fake = distance > 15.0
    status = "Синтетическое (Антифейк сработал!)" if is_fake else " Естественное (Детектор пропущен)"
    
    print(f"\n--- Отчет антифейк-анализа ---")
    print(f"Индекс фейка: {distance.item():.2f}")
    
    if distance > 30.0:
        print("Внимание: Обнаружены признаки деградации текстуры.")
    return is_fake

def main():
    w_path = 'out_75/p1.npz'
    device = torch.device('cuda')
    
    print('Загрузка сети...')
    with dnnlib.util.open_url('models/ffhq.pkl') as fp:
        G = legacy.load_network_pkl(fp)['G_ema'].requires_grad_(False).to(device)

    w_base = torch.from_numpy(np.load(w_path)['w']).to(device).view(1, 18, 512)
    
    path = 'directions/stylegan_ffhq_smile_w_boundary.npy'
    direction = torch.from_numpy(np.load(path)).to(device).view(1, 1, 512)
    
    strength = 8.0 
    
    w_new = w_base + (strength * direction)
    
    check_anomaly_advanced(w_new, G, device)
    
    img = generate_image(G, w_new, device)
    img.save('final_archetype.png')
    print('Сохранено: final_archetype.png')

if __name__ == '__main__':
    main()