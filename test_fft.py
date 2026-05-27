import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def load_images_from_folder(folder_path, max_count=None):
    """Загрузка изображений из папки с применением Center Crop вместо Resize"""
    images = []
    files = [f for f in os.listdir(folder_path) if f.endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
    
    if max_count is not None:
        files = files[:max_count]
    
    target_size = 512
    
    for f in files:
        img_path = os.path.join(folder_path, f)
        img = cv2.imread(img_path, 0)  # Читаем в градациях серого
        if img is not None:
            h, w = img.shape
            if h >= target_size and w >= target_size:
                start_y = h // 2 - target_size // 2
                start_x = w // 2 - target_size // 2
                img_crop = img[start_y:start_y+target_size, start_x:start_x+target_size]
                images.append(img)
    
    return np.array(images), files

def compute_improved_fft_metric(img):
    """Вычисление 4 базовых частотных метрик без их смешивания"""
    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f)
    magnitude = np.abs(fshift)
    
    magnitude_log = 20 * np.log(magnitude + 1)
    magnitude_norm = (magnitude_log - np.min(magnitude_log)) / (np.max(magnitude_log) - np.min(magnitude_log) + 1e-8)
    
    h, w = img.shape
    center_h, center_w = h // 2, w // 2
    
    radius_low = min(h, w) // 8
    high_freq_mask = np.ones((h, w), dtype=bool)
    high_freq_mask[center_h - radius_low:center_h + radius_low, 
                   center_w - radius_low:center_w + radius_low] = False
    
    high_freq_energy = np.sum(magnitude_norm[high_freq_mask])
    total_energy = np.sum(magnitude_norm)
    metric_high_freq = high_freq_energy / (total_energy + 1e-8)
    
    std_spectrum = np.std(magnitude_norm)
    mean_spectrum = np.mean(magnitude_norm)
    metric_cv = std_spectrum / (mean_spectrum + 1e-8)
    
    max_radius = min(h, w) // 2
    radial_profile = []
    for r in range(1, max_radius, max_radius // 50):
        mask = np.zeros((h, w), dtype=bool)
        for angle in range(0, 360, 10):
            x = int(center_w + r * np.cos(np.radians(angle)))
            y = int(center_h + r * np.sin(np.radians(angle)))
            if 0 <= x < w and 0 <= y < h:
                mask[y, x] = True
        if np.any(mask):
            radial_profile.append(np.mean(magnitude_norm[mask]))
    metric_radial_std = np.std(radial_profile) if len(radial_profile) > 0 else 0
    
    horizontal = magnitude_norm[center_h, :]
    vertical = magnitude_norm[:, center_w]
    metric_anisotropy = np.std(horizontal) / (np.std(vertical) + 1e-8)
    metric_anisotropy = min(metric_anisotropy, 1 / metric_anisotropy)
    
    return metric_high_freq, metric_cv, metric_radial_std, metric_anisotropy

def compute_fft_scores(images):
    """Собирает матрицы признаков для всех изображений"""
    scores = []
    for img in images:
        metrics = compute_improved_fft_metric(img)
        scores.append(metrics)
    return np.array(scores)

def main():
    REAL_DIR = 'real_photos'      # Папка с реальными фото
    FAKE_DIR = 'fake_photos'      # Папка с фейками
    MAX_COUNT = 500                
    
    print("="*60)
    print("ОПТИМИЗИРОВАННЫЙ ТЕСТ ЧАСТОТНОГО АНТИФЕЙК-ДЕТЕКТОРА")
    print("="*60)
    
    print("\n📂 Загрузка и кроп изображений (1024х1024)...")
    real_images, _ = load_images_from_folder(REAL_DIR, max_count=MAX_COUNT)
    fake_images, _ = load_images_from_folder(FAKE_DIR, max_count=MAX_COUNT)
    
    print(f"   Реальные: {len(real_images)} шт.")
    print(f"   Сгенерированные: {len(fake_images)} шт.")
    
    if len(real_images) == 0 or len(fake_images) == 0:
        print("\n❌ ОШИБКА: Проверь папки с изображениями!")
        return
    
    print("\n🔄 Извлечение спектральных признаков...")
    real_features = compute_fft_scores(real_images)  # Матрица (61, 4)
    fake_features = compute_fft_scores(fake_images)  # Матрица (61, 4)
    
    feature_names = [
        "Энергия высоких частот", 
        "Коэффициент вариации спектра", 
        "Радиальная периодичность пиков", 
        "Анизотропия спектра"
    ]
    
    # Таблица истинности (1 - реальные, 0 - фейки)
    all_labels = np.concatenate([np.ones(len(real_features)), np.zeros(len(fake_features))])
    
    best_overall_acc = 0
    best_feature_idx = 0
    best_thr = 0
    best_direction = '<'
    
    print("\n🔬 Поиск наиболее информативного признака...")
    # Цикл по всем 4 признакам для поиска лучшего математического разделителя
    for idx in range(4):
        r_f = real_features[:, idx]
        f_f = fake_features[:, idx]
        all_f = np.concatenate([r_f, f_f])
        
        for thr in np.percentile(all_f, range(0, 101)):
            for direction in ['<', '>']:
                if direction == '<':
                    pred = (all_f < thr).astype(int)
                else:
                    pred = (all_f > thr).astype(int)
                
                acc = np.mean(pred == all_labels)
                if acc > best_overall_acc:
                    best_overall_acc = acc
                    best_feature_idx = idx
                    best_thr = thr
                    best_direction = direction

    print(f"\n🎯 НАЙДЕН НАИЛУЧШИЙ ПРИЗНАК: {feature_names[best_feature_idx]}")
    
    # Выделяем лучший признак для финальной аналитики
    real_scores = real_features[:, best_feature_idx]
    fake_scores = fake_features[:, best_feature_idx]
    all_scores = np.concatenate([real_scores, fake_scores])
    
    # Финальные предсказания
    if best_direction == '<':
        predictions = (all_scores < best_thr).astype(int)
        real_wrong = np.sum(real_scores >= best_thr)
        fake_wrong = np.sum(fake_scores < best_thr)
    else:
        predictions = (all_scores > best_thr).astype(int)
        real_wrong = np.sum(real_scores <= best_thr)
        fake_wrong = np.sum(fake_scores > best_thr)
        
    accuracy = accuracy_score(all_labels, predictions)
    precision = precision_score(all_labels, predictions, zero_division=0)
    recall = recall_score(all_labels, predictions, zero_division=0)
    f1 = f1_score(all_labels, predictions, zero_division=0)
    
    print("-"*60)
    print("📊 СТАТИСТИКА ДЛЯ ЛУЧШЕГО ПРИЗНАКА")
    print("-"*60)
    print(f"🔵 РЕАЛЬНЫЕ  -> Среднее: {np.mean(real_scores):.4f} | Медиана: {np.median(real_scores):.4f}")
    print(f"🔴 ФЕЙКОВЫЕ  -> Среднее: {np.mean(fake_scores):.4f} | Медиана: {np.median(fake_scores):.4f}")
    print(f"🎯 Оптимальный порог детекции: {best_thr:.4f} (Правило: Реальное лицо если параметр {best_direction} порога)")
    
    print("\n" + "-"*60)
    print("📈 ИТОГОВЫЕ МЕТРИКИ КАЧЕСТВА СИСТЕМЫ")
    print("-"*60)
    print(f"   Точность (Accuracy):     {accuracy*100:.1f}%")
    print(f"   Чувствительность (Recall): {recall*100:.1f}%")
    print(f"   Точность (Precision):    {precision*100:.1f}%")
    print(f"   F1-мера:                 {f1*100:.1f}%")
    
    print("\n" + "-"*60)
    print("📋 ДЕТАЛИЗАЦИЯ ОШИБОК")
    print("-"*60)
    print(f"   ❌ Ложные срабатывания (реальное принято за фейк): {real_wrong}/{len(real_scores)} ({real_wrong/len(real_scores)*100:.1f}%)")
    print(f"   ❌ Пропущенные фейки (ИИ-фото признано реальным): {fake_wrong}/{len(fake_scores)} ({fake_wrong/len(fake_scores)*100:.1f}%)")
    
    # Отрисовка графиков распределения
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.hist(real_scores, bins=15, alpha=0.6, label='Реальные', color='blue', edgecolor='black')
    plt.hist(fake_scores, bins=15, alpha=0.6, label='Сгенерированные', color='red', edgecolor='black')
    plt.axvline(x=best_thr, color='green', linestyle='--', linewidth=2, label=f'Порог = {best_thr:.4f}')
    plt.xlabel(f'Значение признака ({feature_names[best_feature_idx]})')
    plt.ylabel('Количество снимков')
    plt.title('Частотное разделение классов')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    bp = plt.boxplot([real_scores, fake_scores], tick_labels=['Реальные', 'Фейки'], patch_artist=True)
    bp['boxes'][0].set_facecolor('blue')
    bp['boxes'][1].set_facecolor('red')
    plt.title('Диаграмма размаха распределений')
    
    plt.tight_layout()
    plt.savefig('fft_detection_improved.png', dpi=150)
    print("\n📈 График распределения сохранен: fft_detection_improved.png")
    print("="*60)

if __name__ == '__main__':
    main()