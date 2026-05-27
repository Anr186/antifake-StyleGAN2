import os
import shutil
import subprocess
import sys
from pathlib import Path

def batch_projector(input_folder, output_folder, network='models/ffhq.pkl', num_steps=500):
    """
    Пакетная обработка всех фото из папки через projector.py
    Сохраняет только .npz векторы в одну папку
    """
    os.makedirs(output_folder, exist_ok=True)
    
    # Поддерживаемые форматы
    extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    
    # Находим все фото
    images = []
    for ext in extensions:
        images.extend(list(Path(input_folder).glob(f'*{ext}')))
        images.extend(list(Path(input_folder).glob(f'*{ext.upper()}')))
    
    # Сортируем для воспроизводимости
    images = sorted(images)
    
    print(f"Найдено {len(images)} изображений в папке {input_folder}")
    
    if len(images) == 0:
        print("Нет изображений для обработки!")
        return
    
    # Список уже обработанных
    done_files = set()
    for f in os.listdir(output_folder):
        if f.endswith('_w.npz'):
            done_files.add(f.replace('_w.npz', ''))
    
    temp_dir = 'temp_projector_output'
    os.makedirs(temp_dir, exist_ok=True)
    
    success_count = 0
    skip_count = 0
    
    for i, img_path in enumerate(images):
        img_name = img_path.stem
        
        # Пропускаем уже обработанные
        if img_name in done_files:
            print(f"\n[{i+1}/{len(images)}] ⏭️ Пропуск (уже есть): {img_path.name}")
            skip_count += 1
            continue
        
        print(f"\n[{i+1}/{len(images)}] Обработка: {img_path.name}")
        
        # Временная папка для этого фото
        temp_out = os.path.join(temp_dir, img_name)
        os.makedirs(temp_out, exist_ok=True)
        
        # Команда запуска projector.py с отключенным сохранением видео
        cmd = [
            sys.executable, 'projector.py',
            '--network', network,
            '--target', str(img_path),
            '--outdir', temp_out,
            '--num-steps', str(num_steps),
            '--save-video', 'False'
        ]
        
        try:
            # Запускаем проектор
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            
            # Ищем сгенерированный .npz файл
            npz_file = os.path.join(temp_out, 'projected_w.npz')
            if os.path.exists(npz_file):
                dst_file = os.path.join(output_folder, f'{img_name}_w.npz')
                shutil.copy2(npz_file, dst_file)
                print(f"  ✅ Вектор сохранен: {dst_file}")
                success_count += 1
            else:
                print(f"  ❌ Файл projected_w.npz не найден для {img_name}")
                
            # Очищаем временную папку
            shutil.rmtree(temp_out, ignore_errors=True)
                
        except subprocess.TimeoutExpired:
            print(f"  ⏰ Таймаут (300 сек) для {img_path.name}")
        except subprocess.CalledProcessError as e:
            print(f"  ❌ Ошибка: {e.stderr[:200] if e.stderr else 'Unknown error'}")
        except Exception as e:
            print(f"  ❌ Неожиданная ошибка: {e}")
    
    # Удаляем временную папку
    shutil.rmtree(temp_dir, ignore_errors=True)
    
    print(f"\n{'='*50}")
    print(f"🎉 ГОТОВО!")
    print(f"   Успешно обработано: {success_count}")
    print(f"   Пропущено (уже есть): {skip_count}")
    print(f"   Всего: {len(images)}")
    print(f"   Векторы сохранены в: {output_folder}")
    print(f"{'='*50}")

if __name__ == '__main__':
    INPUT_FOLDER = 'real_photos'      # папка с исходными фото
    OUTPUT_FOLDER = 'real_vectors'    # папка для векторов
    NETWORK = 'models/ffhq.pkl'       # путь к модели
    STEPS = 100                      # количество шагов (300 для скорости)
    
    batch_projector(INPUT_FOLDER, OUTPUT_FOLDER, NETWORK, STEPS)