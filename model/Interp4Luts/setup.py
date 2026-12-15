from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


setup(
    name='linear_interp',
    ext_modules=[
        CUDAExtension('linear_interp', [
            'src/linear_interp_cuda.cpp',
            'src/linear_interp_kernel.cu',
        ])
    ],
    cmdclass={
        'build_ext': BuildExtension
    },
)
