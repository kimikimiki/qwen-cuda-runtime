"""Build the registered C++/CUDA operators used by the runtime."""

from __future__ import annotations

import os
from pathlib import Path


def _find_cuda_home() -> Path:
    """Return a CUDA toolkit whose major version matches the installed PyTorch."""
    explicit = os.environ.get("CUDA_HOME")
    if explicit:
        return Path(explicit)

    # CUDA pip wheels place nvcc in site-packages/nvidia/cu13/bin.
    import nvidia

    for package_root in map(Path, nvidia.__path__):
        candidate = package_root / "cu13"
        if (candidate / "bin" / "nvcc").is_file():
            return candidate
    return Path("/usr/local/cuda")


CUDA_HOME = _find_cuda_home()
os.environ["CUDA_HOME"] = str(CUDA_HOME)


def _cuda_link_directory(cuda_home: Path) -> Path:
    """Create unversioned linker names without modifying the pip CUDA package."""
    source_dir = cuda_home / "lib"
    link_dir = Path(__file__).parent / "build" / "cuda-link"
    link_dir.mkdir(parents=True, exist_ok=True)
    for soname in ("libcudart.so.13",):
        source = source_dir / soname
        target = link_dir / soname.rsplit(".", 1)[0]
        if source.exists() and not target.exists():
            target.symlink_to(source)
    return link_dir


CUDA_LINK_DIR = _cuda_link_directory(CUDA_HOME)

from setuptools import find_packages, setup  # noqa: E402
from torch.utils.cpp_extension import BuildExtension, CUDAExtension  # noqa: E402


setup(
    packages=find_packages(),
    ext_modules=[
        CUDAExtension(
            name="qwen_cuda_runtime._C",
            sources=[
                "csrc/registration.cpp",
                "csrc/rms_norm.cu",
                "csrc/activation.cu",
                "csrc/weight_only.cu",
                "csrc/rope_cache.cu",
                "csrc/paged_attention.cu",
            ],
            include_dirs=[str(Path("csrc").resolve())],
            library_dirs=[str(CUDA_HOME / "lib"), str(CUDA_LINK_DIR)],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": [
                    "-O3",
                    "--use_fast_math",
                    "--threads=2",
                    "-lineinfo",
                    "-std=c++17",
                    # The pip environment currently pairs nvcc 13.2 with CUDA 13.0 runtime headers.
                    # NVIDIA supports this minor-version pairing, but CCCL rejects it by default.
                    "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",
                    "-gencode=arch=compute_86,code=sm_86",
                ],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=True)},
)
