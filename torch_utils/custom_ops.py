import os
import sys
import importlib
import torch
from torch.utils.cpp_extension import _get_build_directory

def get_plugin(module_name: str, sources: list, **build_kwargs) -> 'ModuleType':
    if module_name in sys.modules:
        return sys.modules[module_name]

    pkg_dir = os.path.dirname(__file__)
    sources = [os.path.join(pkg_dir, src) for src in sources]

    # 1. Принудительно определяем директорию сборки до компиляции
    build_dir = _get_build_directory(module_name, verbose=False)

    if os.name == 'nt':
        # Помогаем Windows найти зависимости PyTorch и CUDA
        torch_lib_dir = os.path.join(os.path.dirname(torch.__file__), 'lib')
        if os.path.exists(torch_lib_dir):
            os.add_dll_directory(torch_lib_dir)
        
        cuda_bin_dir = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin"
        if os.path.exists(cuda_bin_dir):
            os.add_dll_directory(cuda_bin_dir)

        # Добавляем саму папку сборки в разрешенные пути для DLL/PYD
        if os.path.exists(build_dir):
            os.add_dll_directory(build_dir)

    print(f"\n[DEBUG] Starting compilation for: {module_name}...")
    
    # 2. Компилируем
    torch.utils.cpp_extension.load(
        name=module_name, 
        verbose=True, 
        sources=sources, 
        **build_kwargs
    )
    
    # 3. Добавляем путь в sys.path и разрешенные директории ПЕРЕД импортом
    if build_dir not in sys.path:
        sys.path.append(build_dir)
        
    if os.name == 'nt' and os.path.exists(build_dir):
        os.add_dll_directory(build_dir)

    # 4. Импортируем напрямую
    return importlib.import_module(module_name)