import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import dnnlib
import legacy

def get_w_avg_from_network(network_pkl='models/ffhq.pkl'):
    """Получение w_avg из предобученной сети FFHQ"""
    device = torch.device('cuda')
    print(f"\n📦 Загрузка сети из {network_pkl} для получения w_avg...")
    with dnnlib.util.open_url(network_pkl) as fp:
        G = legacy.load_network_pkl(fp)['G_ema'].requires_grad_(False).to(device)
    
    # w_avg имеет форму (512,) — это один слой
    w_avg_single = G.mapping.w_avg.cpu().numpy()
    print(f"   w_avg получен (форма: {w_avg_single.shape})")
    
    # Векторы у тебя имеют форму (9216,) — 18 слоев × 512
    # Нужно повторить w_avg для всех 18 слоев
    num_ws = G.mapping.num_ws  # должно быть 18
    w_avg_full = np.tile(w_avg_single, num_ws)  # (18*512,) = (9216,)
    print(f"   w_avg расширен до формы: {w_avg_full.shape}")
    
    return w_avg_full

def load_vectors_from_folder(folder_path):
    """Загрузка всех .npz векторов из папки"""
    vectors = []
    files = [f for f in os.listdir(folder_path) if f.endswith('.npz')]
    
    for f in files:
        w = np.load(os.path.join(folder_path, f))['w']
        vectors.append(w.flatten())
    
    return np.array(vectors), files

def compute_l2_distances(vectors, w_avg):
    """Вычисление L2-дистанции от среднего вектора"""
    return np.linalg.norm(vectors - w_avg, axis=1)

def main():
    # ПУТИ К ПАПКАМ (ИЗМЕНИ ПОД СЕБЯ)
    REAL_DIR = 'test_vectors/real'      # папка с реальными векторами
    FAKE_DIR = 'test_vectors/fake'      # папка с сгенерированными векторами
    NETWORK = 'models/ffhq.pkl'         # путь к модели
    
    print("="*60)
    print("ТЕСТИРОВАНИЕ АНТИФЕЙК-ДЕТЕКТОРА")
    print("="*60)
    
    # 1. Загружаем w_avg из сети и расширяем до 18 слоев
    w_avg = get_w_avg_from_network(NETWORK)
    
    # 2. Загружаем векторы
    print("\n📂 Загрузка векторов...")
    real_vectors, real_files = load_vectors_from_folder(REAL_DIR)
    fake_vectors, fake_files = load_vectors_from_folder(FAKE_DIR)
    
    print(f"   Реальные: {len(real_vectors)} шт.")
    print(f"   Сгенерированные: {len(fake_vectors)} шт.")
    print(f"   Размерность векторов: {real_vectors.shape[1]}")
    
    # 3. Вычисляем L2-дистанции
    real_dist = compute_l2_distances(real_vectors, w_avg)
    fake_dist = compute_l2_distances(fake_vectors, w_avg)
    
    # 4. Статистика
    print("\n" + "-"*60)
    print("📊 СТАТИСТИКА РАСПРЕДЕЛЕНИЙ (w_avg из FFHQ, 18 слоев)")
    print("-"*60)
    
    print(f"\n🔵 РЕАЛЬНЫЕ ФОТО ({len(real_vectors)} шт):")
    print(f"   Средняя дистанция: {np.mean(real_dist):.2f}")
    print(f"   Медиана: {np.median(real_dist):.2f}")
    print(f"   Мин: {np.min(real_dist):.2f}")
    print(f"   Макс: {np.max(real_dist):.2f}")
    print(f"   Стандартное отклонение: {np.std(real_dist):.2f}")
    
    print(f"\n🔴 СГЕНЕРИРОВАННЫЕ ({len(fake_vectors)} шт):")
    print(f"   Средняя дистанция: {np.mean(fake_dist):.2f}")
    print(f"   Медиана: {np.median(fake_dist):.2f}")
    print(f"   Мин: {np.min(fake_dist):.2f}")
    print(f"   Макс: {np.max(fake_dist):.2f}")
    print(f"   Стандартное отклонение: {np.std(fake_dist):.2f}")
    
    # 5. Подбор оптимального порога
    all_dists = np.concatenate([real_dist, fake_dist])
    all_labels = np.concatenate([np.ones(len(real_dist)), np.zeros(len(fake_dist))])
    
    best_thr = 0
    best_acc = 0
    
    for thr in np.percentile(all_dists, range(0, 101)):
        pred = (all_dists > thr).astype(int)
        acc = np.mean(pred == all_labels)
        if acc > best_acc:
            best_acc = acc
            best_thr = thr
    
    print(f"\n🎯 ОПТИМАЛЬНЫЙ ПОРОГ: {best_thr:.2f}")
    print(f"   Точность при этом пороге: {best_acc*100:.1f}%")
    
    # 6. Оценка качества детекции (Реальные > порог, Фейки <= порог)
    predictions = (all_dists > best_thr).astype(int)
    
    accuracy = np.mean(predictions == all_labels)
    
    # Истинные реальные (True Positives) и Истинные фейки (True Negatives)
    tp = np.sum((predictions == 1) & (all_labels == 1))
    fp = np.sum((predictions == 1) & (all_labels == 0))
    fn = np.sum((predictions == 0) & (all_labels == 1))
    tn = np.sum((predictions == 0) & (all_labels == 0))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    print("\n" + "-"*60)
    print("📈 МЕТРИКИ КАЧЕСТВА ДЕТЕКЦИИ")
    print("-"*60)
    print(f"   Точность (Accuracy):     {accuracy*100:.1f}%")
    print(f"   Чувствительность (Recall): {recall*100:.1f}%")
    print(f"   Точность (Precision):    {precision*100:.1f}%")
    print(f"   F1-мера:                 {f1*100:.1f}%")
    
    # 7. Ошибки
    print("\n" + "-"*60)
    print("📋 ДЕТАЛИЗАЦИЯ ОШИБОК")
    print("-"*60)
    
    # Реальное фото ошибочно признано фейком, если его дистанция оказалась МЕНЬШЕ или РАВНА порогу
    real_wrong = np.sum(real_dist <= best_thr)
    # Фейк ошибочно признан реальным, если его дистанция оказалась БОЛЬШЕ порога
    fake_wrong = np.sum(fake_dist > best_thr)
    
    print(f"   ❌ Ложные срабатывания (реальное признано фейком): {real_wrong}/{len(real_dist)} ({real_wrong/len(real_dist)*100:.1f}%)")
    print(f"   ❌ Пропущенные фейки (фейк признан реальным): {fake_wrong}/{len(fake_dist)} ({fake_wrong/len(fake_dist)*100:.1f}%)")
    
    # 8. Визуализация
    plt.figure(figsize=(14, 5))
    
    plt.subplot(1, 3, 1)
    plt.hist(real_dist, bins=20, alpha=0.7, label='Реальные', color='blue', edgecolor='black')
    plt.hist(fake_dist, bins=20, alpha=0.7, label='Сгенерированные', color='red', edgecolor='black')
    plt.axvline(x=best_thr, color='green', linestyle='--', linewidth=2, label=f'Порог = {best_thr:.1f}')
    plt.xlabel('L2-дистанция от w_avg (FFHQ, 18 слоев)')
    plt.ylabel('Количество')
    plt.title('Распределение L2-дистанций')
    plt.legend()
    
    plt.subplot(1, 3, 2)
    bp = plt.boxplot([real_dist, fake_dist], tick_labels=['Реальные', 'Фейки'], patch_artist=True)
    bp['boxes'][0].set_facecolor('blue')
    bp['boxes'][1].set_facecolor('red')
    plt.ylabel('L2-дистанция')
    plt.title('Сравнение распределений')
    
    plt.subplot(1, 3, 3)
    plt.scatter(np.zeros(len(real_dist)), real_dist, alpha=0.5, color='blue', label='Реальные')
    plt.scatter(np.ones(len(fake_dist)), fake_dist, alpha=0.5, color='red', label='Фейки')
    plt.axhline(y=best_thr, color='green', linestyle='--', label=f'Порог = {best_thr:.1f}')
    plt.xticks([0, 1], ['Реальные', 'Фейки'])
    plt.ylabel('L2-дистанция')
    plt.title('Точечное распределение')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('detection_results_correct.png', dpi=150)
    print("\n📈 График сохранен: detection_results_correct.png")
    plt.show()
    
    # 9. Аномалии в реальных фото
    print("\n" + "-"*60)
    print("🔍 АНОМАЛИИ В РЕАЛЬНЫХ ФОТО")
    print("-"*60)
    
    sorted_idx = np.argsort(real_dist)
    print("\n   Самые близкие к w_avg (обычные лица):")
    for i in range(min(3, len(real_files))):
        print(f"      {real_files[sorted_idx[i]]}: {real_dist[sorted_idx[i]]:.2f}")
    
    print("\n   Самые далекие от w_avg (необычные/свет/ракурс):")
    for i in range(min(3, len(real_files))):
        idx = sorted_idx[-(i+1)]
        print(f"      {real_files[idx]}: {real_dist[idx]:.2f} ← аномалия")
    
    print("\n" + "="*60)
    print("🎉 ТЕСТИРОВАНИЕ ЗАВЕРШЕНО")
    print("="*60)
    print(f"\n💡 ВЫВОД:")
    print(f"   Оптимальный порог: {best_thr:.2f}")
    print(f"   Точность детекции: {accuracy*100:.1f}%")
    print(f"   Ошибки: {real_wrong} ложных срабатываний, {fake_wrong} пропущенных фейков")

if __name__ == '__main__':
    main()