// #include "quadrilinear4d_kernel.h"
#include <torch/extension.h>
// #include <THC/THC.h>

int quadrilinear4d_forward_cuda(torch::Tensor luts, torch::Tensor tri_index, torch::Tensor image1, torch::Tensor image2, torch::Tensor image3, torch::Tensor image4, torch::Tensor output,
                           int lut_dim, int shift, float binsize, int width, int height, int batch);

int quadrilinear4d_backward_cuda(torch::Tensor luts, torch::Tensor tri_index, torch::Tensor weight_grad, torch::Tensor image1, torch::Tensor image2, torch::Tensor image3, torch::Tensor image4, torch::Tensor output_grad,
                             int luts_dim, int shift, float binsize, int width, int height, int batch);

int trilinear3d_forward_cuda(torch::Tensor luts, torch::Tensor image1, torch::Tensor image2, torch::Tensor image3, torch::Tensor output,
                             int luts_dim, float binsize, int width, int height, int batch);

int trilinear3d_backward_cuda(torch::Tensor luts, torch::Tensor weight_grad, torch::Tensor image1, torch::Tensor image2, torch::Tensor image3, torch::Tensor output_grad,
                             int luts_dim, float binsize, int width, int height, int batch);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("interp_4d_forward", &quadrilinear4d_forward_cuda, "Quadrilinear forward");
  m.def("interp_4d_backward", &quadrilinear4d_backward_cuda, "Quadrilinear backward");
  m.def("interp_3d_forward", &trilinear3d_forward_cuda, "Trilinear forward");
  m.def("interp_3d_backward", &trilinear3d_backward_cuda, "Trilinear backward");
}
