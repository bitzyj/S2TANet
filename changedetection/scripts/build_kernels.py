"""Build both optional CUDA extensions in place from their own directories."""
from pathlib import Path
import subprocess
import sys


def main():
    import torch
    from torch.utils.cpp_extension import CUDA_HOME
    if not torch.cuda.is_available() or CUDA_HOME is None:
        raise SystemExit('A CUDA-enabled PyTorch, GPU, compiler, and CUDA Toolkit are required. Use --backend torch otherwise.')
    if sys.platform == 'win32':
        raise SystemExit('These upstream build scripts target Linux. Use --backend torch on Windows, or build in a Linux environment.')
    root = Path(__file__).resolve().parents[2] / 'kernels'
    for name in ('dcnv3', 'selective_scan'):
        subprocess.run([sys.executable, 'setup.py', 'build_ext', '--inplace'], cwd=root / name, check=True)


if __name__ == '__main__':
    main()
