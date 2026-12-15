#include <math.h>
#include <float.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <torch/extension.h>
using namespace std;
#include <assert.h>
// CUDA runtime
#include <cuda.h>
#include <cuda_runtime.h>


#define CUDA_1D_KERNEL_LOOP(i, n)                            \
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; \
            i += blockDim.x * gridDim.x)


/* 
-----------------------------
QuadriLinear Interp Forward
-----------------------------
*/
__global__ void QuadriLinearForward(const int nthreads, const float* luts, const float* tri_index, const float* image1, const float* image2, const float* image3, const float* image4, float* output, const int dim, const int shift, const float binsize, const int width, const int height, const int batch) {
        CUDA_1D_KERNEL_LOOP(index, nthreads) {

        int index_batch = floor(index / (width * height));
        int index_height = floor((index - (index_batch * width * height)) / width);
        int index_width = index - index_batch * width * height - index_height * width;

        float a = fminf(fmaxf(image1[index_batch*1*height*width + index_height*width + index_width], 0.0f), 255.0f);
        float b = fminf(fmaxf(image2[index_batch*1*height*width + index_height*width + index_width], 0.0f), 255.0f);
        float c = fminf(fmaxf(image3[index_batch*1*height*width + index_height*width + index_width], 0.0f), 255.0f);
        float d = fminf(fmaxf(image4[index_batch*1*height*width + index_height*width + index_width], 0.0f), 255.0f);
        
        int a_id = floor(a / binsize);
        int b_id = floor(b / binsize);
        int c_id = floor(c / binsize);
        int d_id = floor(d / binsize);

        int a_d = fmod(a,binsize);
        int b_d = fmod(b,binsize);
        int c_d = fmod(c,binsize);
        int d_d = fmod(d,binsize);

        int tri_index_id = (a_d*binsize*binsize*binsize + b_d*binsize*binsize + c_d*binsize + d_d)*8;

        float w0 = tri_index[tri_index_id] / binsize;
        float w1 = tri_index[tri_index_id+1] / binsize;
        float w2 = tri_index[tri_index_id+2] / binsize;
        float w3 = tri_index[tri_index_id+3] / binsize;
        float w4 = tri_index[tri_index_id+4] / binsize;

        int index_o1 = tri_index[tri_index_id+5];
        int index_o2 = tri_index[tri_index_id+6];
        int index_o3 = tri_index[tri_index_id+7];

        int index_o1_4 = index_o1 & 1;
        int index_o1_3 = (index_o1 >> 1) & 1;
        int index_o1_2 = (index_o1 >> 2) & 1;
        int index_o1_1 = (index_o1 >> 3) & 1;
        int index_o2_4 = index_o2 & 1;
        int index_o2_3 = (index_o2 >> 1) & 1;
        int index_o2_2 = (index_o2 >> 2) & 1;
        int index_o2_1 = (index_o2 >> 3) & 1;
        int index_o3_4 = index_o3 & 1;
        int index_o3_3 = (index_o3 >> 1) & 1;
        int index_o3_2 = (index_o3 >> 2) & 1;
        int index_o3_1 = (index_o3 >> 3) & 1;

        int id0 = (a_id * dim * dim * dim + b_id * dim * dim + c_id * dim + d_id)*shift*shift;
        int id1 = ((a_id + index_o1_1) * dim * dim * dim + (b_id + index_o1_2) * dim * dim + (c_id + index_o1_3) * dim + (d_id + index_o1_4))*shift*shift;
        int id2 = ((a_id + index_o2_1) * dim * dim * dim + (b_id + index_o2_2) * dim * dim + (c_id + index_o2_3) * dim + (d_id + index_o2_4))*shift*shift;
        int id3 = ((a_id + index_o3_1) * dim * dim * dim + (b_id + index_o3_2) * dim * dim + (c_id + index_o3_3) * dim + (d_id + index_o3_4))*shift*shift;
        int id4 = ((a_id + 1) * dim * dim * dim + (b_id + 1) * dim * dim + (c_id + 1) * dim + (d_id + 1))*shift*shift;

        int input_index = index_batch*1*height*width + index_height*width + index_width;
        int output_index = floor(input_index/width) * (width*shift*shift) + shift*(input_index-width*floor(input_index/width));
        int index_correct;

        for (int i = 0; i < shift*shift; i += 1)
        {   
            index_correct = output_index+floor(i/shift)*width*shift+(i-floor(i/shift)*shift);
            output[index_correct] = w0 * luts[id0+i] + w1 * luts[id1+i] + w2 * luts[id2+i] + w3 * luts[id3+i] + w4 * luts[id4+i];
        }
    }
}


int QuadriLinearForwardLaucher(const float* luts, const float* tri_index, const float* image1, const float* image2, const float* image3, const float* image4, float* output, const int luts_dim, const int shift, const float binsize, const int width, const int height, const int batch) {
    const int kThreadsPerBlock = 1024;
    const int output_size = height * width * batch;
    cudaError_t err;


    QuadriLinearForward<<<(output_size + kThreadsPerBlock - 1) / kThreadsPerBlock, kThreadsPerBlock, 0>>>(output_size, luts, tri_index, image1, image2, image3, image4, output, luts_dim, shift, binsize, width, height, batch);

    err = cudaGetLastError();
    if(cudaSuccess != err) {
        fprintf( stderr, "cudaCheckError() failed : %s\n", cudaGetErrorString( err ) );
        exit( -1 );
    }

    return 1;
}

int quadrilinear4d_forward_cuda(torch::Tensor luts, torch::Tensor tri_index, torch::Tensor image1, torch::Tensor image2, torch::Tensor image3, torch::Tensor image4, torch::Tensor output,
                             int luts_dim, int shift, float binsize, int width, int height, int batch)
{
    // Grab the input tensor
    float * luts_flat = luts.data_ptr<float>();
    float * tri_index_flat = tri_index.data_ptr<float>();
    float * image_flat1 = image1.data_ptr<float>();
    float * image_flat2 = image2.data_ptr<float>();
    float * image_flat3 = image3.data_ptr<float>();
    float * image_flat4 = image4.data_ptr<float>();
    float * output_flat = output.data_ptr<float>();

    QuadriLinearForwardLaucher(luts_flat, tri_index_flat, image_flat1, image_flat2, image_flat3, image_flat4, output_flat, luts_dim, shift, binsize, width, height, batch);

    return 1;
}


/* 
-----------------------------
QuadriLinear Interp Backward
-----------------------------
*/
__global__ void QuadriLinearBackward(const int nthreads, const float* luts, const float* tri_index, float* weight_grad, const float* image1, const float* image2, const float* image3, const float* image4, float* output_grad, const int dim, const int shift, const float binsize, const int width, const int height, const int batch) {
        CUDA_1D_KERNEL_LOOP(index, nthreads) {
        
        int index_batch = floor(index / (width * height));
        int index_height = floor((index - (index_batch * width * height)) / width);
        int index_width = index - index_batch * width * height - index_height * width;

        float a = fminf(fmaxf(image1[index_batch*1*height*width + index_height*width + index_width], 0.0f), 255.0f);
        float b = fminf(fmaxf(image2[index_batch*1*height*width + index_height*width + index_width], 0.0f), 255.0f);
        float c = fminf(fmaxf(image3[index_batch*1*height*width + index_height*width + index_width], 0.0f), 255.0f);
        float d = fminf(fmaxf(image4[index_batch*1*height*width + index_height*width + index_width], 0.0f), 255.0f);
        
        int a_id = floor(a / binsize);
        int b_id = floor(b / binsize);
        int c_id = floor(c / binsize);
        int d_id = floor(d / binsize);

        int a_d = fmod(a,binsize);
        int b_d = fmod(b,binsize);
        int c_d = fmod(c,binsize);
        int d_d = fmod(d,binsize);

        int tri_index_id = (a_d*binsize*binsize*binsize + b_d*binsize*binsize + c_d*binsize + d_d)*8;

        float w0 = tri_index[tri_index_id] / binsize;
        float w1 = tri_index[tri_index_id+1] / binsize;
        float w2 = tri_index[tri_index_id+2] / binsize;
        float w3 = tri_index[tri_index_id+3] / binsize;
        float w4 = tri_index[tri_index_id+4] / binsize;

        int index_o1 = tri_index[tri_index_id+5];
        int index_o2 = tri_index[tri_index_id+6];
        int index_o3 = tri_index[tri_index_id+7];

        int index_o1_4 = index_o1 & 1;
        int index_o1_3 = (index_o1 >> 1) & 1;
        int index_o1_2 = (index_o1 >> 2) & 1;
        int index_o1_1 = (index_o1 >> 3) & 1;
        int index_o2_4 = index_o2 & 1;
        int index_o2_3 = (index_o2 >> 1) & 1;
        int index_o2_2 = (index_o2 >> 2) & 1;
        int index_o2_1 = (index_o2 >> 3) & 1;
        int index_o3_4 = index_o3 & 1;
        int index_o3_3 = (index_o3 >> 1) & 1;
        int index_o3_2 = (index_o3 >> 2) & 1;
        int index_o3_1 = (index_o3 >> 3) & 1;

        int id0 = (a_id * dim * dim * dim + b_id * dim * dim + c_id * dim + d_id)*shift*shift;
        int id1 = ((a_id + index_o1_1) * dim * dim * dim + (b_id + index_o1_2) * dim * dim + (c_id + index_o1_3) * dim + (d_id + index_o1_4))*shift*shift;
        int id2 = ((a_id + index_o2_1) * dim * dim * dim + (b_id + index_o2_2) * dim * dim + (c_id + index_o2_3) * dim + (d_id + index_o2_4))*shift*shift;
        int id3 = ((a_id + index_o3_1) * dim * dim * dim + (b_id + index_o3_2) * dim * dim + (c_id + index_o3_3) * dim + (d_id + index_o3_4))*shift*shift;
        int id4 = ((a_id + 1) * dim * dim * dim + (b_id + 1) * dim * dim + (c_id + 1) * dim + (d_id + 1))*shift*shift;

        // 4x4 output pixel
        int input_index = index_batch*1*height*width + index_height*width + index_width;
        int output_index = floor(input_index/width) * (width*shift*shift) + shift*(input_index-width*floor(input_index/width));
        int index_correct;

        // for 4x4 pixel
        for (int i = 0; i < shift*shift; i += 1)
        {   
            index_correct = output_index+floor(i/shift)*width*shift+(i-floor(i/shift)*shift);
            weight_grad[input_index] = output_grad[index_correct]*(w0 * luts[id0+i] + w1 * luts[id1+i] + w2 * luts[id2+i] + w3 * luts[id3+i] + w4 * luts[id4+i]);
        }
    }
}


int QuadriLinearBackwardLaucher(const float* luts, const float* tri_index, float* weight_grad, const float* image1, const float* image2, const float* image3, const float* image4, float* output_grad, const int luts_dim, const int shift, const float binsize, const int width, const int height, const int batch) {
    const int kThreadsPerBlock = 1024;
    const int output_size = height * width * batch;
    cudaError_t err;


    QuadriLinearBackward<<<(output_size + kThreadsPerBlock - 1) / kThreadsPerBlock, kThreadsPerBlock, 0>>>(output_size, luts, tri_index, weight_grad, image1, image2, image3, image4, output_grad, luts_dim, shift, binsize, width, height, batch);

    err = cudaGetLastError();
    if(cudaSuccess != err) {
        fprintf( stderr, "cudaCheckError() failed : %s\n", cudaGetErrorString( err ) );
        exit( -1 );
    }

    return 1;
}

int quadrilinear4d_backward_cuda(torch::Tensor luts, torch::Tensor tri_index, torch::Tensor weight_grad, torch::Tensor image1, torch::Tensor image2, torch::Tensor image3, torch::Tensor image4, torch::Tensor output_grad,
                             int luts_dim, int shift, float binsize, int width, int height, int batch)
{
    // Grab the input tensor
    float * luts_flat = luts.data_ptr<float>();
    float * tri_index_flat = tri_index.data_ptr<float>();
    float * weight_grad_flat = weight_grad.data_ptr<float>();
    float * image_flat1 = image1.data_ptr<float>();
    float * image_flat2 = image2.data_ptr<float>();
    float * image_flat3 = image3.data_ptr<float>();
    float * image_flat4 = image4.data_ptr<float>();
    float * output_grad_flat = output_grad.data_ptr<float>();

    QuadriLinearBackwardLaucher(luts_flat, tri_index_flat, weight_grad_flat, image_flat1, image_flat2, image_flat3, image_flat4, output_grad_flat, luts_dim, shift, binsize, width, height, batch);

    return 1;
}


/* 
-----------------------------
TriLinear Interp Forward
-----------------------------
*/
__global__ void TriLinearForward(const int nthreads, const float* luts, const float* image1, const float* image2, const float* image3, float* output, const int dim, const float binsize, const int width, const int height, const int batch) {
        CUDA_1D_KERNEL_LOOP(index, nthreads) {
        
        int index_batch = floor(index / (width * height));
        int index_height = floor((index - (index_batch * width * height)) / width);
        int index_width = index - index_batch * width * height - index_height * width;

        float a = image1[index_batch*1*height*width + index_height*width + index_width];
        float b = image2[index_batch*1*height*width + index_height*width + index_width];
        float c = image3[index_batch*1*height*width + index_height*width + index_width];
        
        int a_id = floor(a / binsize);
        int b_id = floor(b / binsize);
        int c_id = floor(c / binsize);

        float a_d = fmod(a,binsize) / binsize;
        float b_d = fmod(b,binsize) / binsize;
        float c_d = fmod(c,binsize) / binsize;        

        int id000 = a_id * dim * dim + b_id * dim + c_id;
        int id010 = a_id * dim * dim + (b_id + 1) * dim + c_id;
        int id001 = a_id * dim * dim + b_id * dim + (c_id + 1);
        int id011 = a_id * dim * dim + (b_id + 1) * dim + (c_id + 1);

        int id100 = (a_id + 1) * dim * dim + b_id * dim + c_id;
        int id110 = (a_id + 1) * dim * dim + (b_id + 1) * dim + c_id;
        int id101 = (a_id + 1) * dim * dim + b_id * dim + (c_id + 1);
        int id111 = (a_id + 1) * dim * dim + (b_id + 1) * dim + (c_id + 1);

        float w000 = (1-a_d)*(1-b_d)*(1-c_d);
        float w010 = (1-a_d)*b_d*(1-c_d);
        float w001 = (1-a_d)*(1-b_d)*c_d;
        float w011 = (1-a_d)*b_d*c_d;

        float w100 = a_d*(1-b_d)*(1-c_d);
        float w110 = a_d*b_d*(1-c_d);
        float w101 = a_d*(1-b_d)*c_d;
        float w111 = a_d*b_d*c_d;

        int output_index = index_batch*1*height*width + index_height*width + index_width;

        output[output_index] = w000 * luts[id000] + w010 * luts[id010] + w001 * luts[id001] + 
                                w011 * luts[id011] + w100 * luts[id100] + w110 * luts[id110] +
                                w101 * luts[id101] +  w111 * luts[id111] ;
        }
}


int TriLinearForwardLaucher(const float* luts, const float* image1, const float* image2, const float* image3, float* output, const int luts_dim, const float binsize, const int width, const int height, const int batch) {
    const int kThreadsPerBlock = 1024;
    const int output_size = height * width * batch;
    cudaError_t err;


    TriLinearForward<<<(output_size + kThreadsPerBlock - 1) / kThreadsPerBlock, kThreadsPerBlock, 0>>>(output_size, luts, image1, image2, image3, output, luts_dim, binsize, width, height, batch);

    err = cudaGetLastError();
    if(cudaSuccess != err) {
        fprintf( stderr, "cudaCheckError() failed : %s\n", cudaGetErrorString( err ) );
        exit( -1 );
    }

    return 1;
}

int trilinear3d_forward_cuda(torch::Tensor luts, torch::Tensor image1, torch::Tensor image2, torch::Tensor image3, torch::Tensor output,
                             int luts_dim, float binsize, int width, int height, int batch)
{
    // Grab the input tensor
    float * luts_flat = luts.data_ptr<float>();
    float * image_flat1 = image1.data_ptr<float>();
    float * image_flat2 = image2.data_ptr<float>();
    float * image_flat3 = image3.data_ptr<float>();
    float * output_flat = output.data_ptr<float>();

    TriLinearForwardLaucher(luts_flat, image_flat1, image_flat2, image_flat3, output_flat, luts_dim, binsize, width, height, batch);

    return 1;
}


/* 
-----------------------------
TriLinear Interp Backward
-----------------------------
*/
__global__ void TriLinearBackward(const int nthreads, const float* luts, float* weight_grad, const float* image1, const float* image2, const float* image3, float* output_grad, const int dim, const float binsize, const int width, const int height, const int batch) {
        CUDA_1D_KERNEL_LOOP(index, nthreads) {
        
        int index_batch = floor(index / (width * height));
        int index_height = floor((index - (index_batch * width * height)) / width);
        int index_width = index - index_batch * width * height - index_height * width;

        float a = image1[index_batch*1*height*width + index_height*width + index_width];
        float b = image2[index_batch*1*height*width + index_height*width + index_width];
        float c = image3[index_batch*1*height*width + index_height*width + index_width];
        
        int a_id = floor(a / binsize);
        int b_id = floor(b / binsize);
        int c_id = floor(c / binsize);

        float a_d = fmod(a,binsize) / binsize;
        float b_d = fmod(b,binsize) / binsize;
        float c_d = fmod(c,binsize) / binsize;        

        int id000 = a_id * dim * dim + b_id * dim + c_id;
        int id010 = a_id * dim * dim + (b_id + 1) * dim + c_id;
        int id001 = a_id * dim * dim + b_id * dim + (c_id + 1);
        int id011 = a_id * dim * dim + (b_id + 1) * dim + (c_id + 1);

        int id100 = (a_id + 1) * dim * dim + b_id * dim + c_id;
        int id110 = (a_id + 1) * dim * dim + (b_id + 1) * dim + c_id;
        int id101 = (a_id + 1) * dim * dim + b_id * dim + (c_id + 1);
        int id111 = (a_id + 1) * dim * dim + (b_id + 1) * dim + (c_id + 1);

        float w000 = (1-a_d)*(1-b_d)*(1-c_d);
        float w010 = (1-a_d)*b_d*(1-c_d);
        float w001 = (1-a_d)*(1-b_d)*c_d;
        float w011 = (1-a_d)*b_d*c_d;

        float w100 = a_d*(1-b_d)*(1-c_d);
        float w110 = a_d*b_d*(1-c_d);
        float w101 = a_d*(1-b_d)*c_d;
        float w111 = a_d*b_d*c_d;

        int w_index = index_batch*1*height*width + index_height*width + index_width;

        weight_grad[w_index] = output_grad[w_index]*(w000 * luts[id000] + w010 * luts[id010] + w001 * luts[id001] + 
                                w011 * luts[id011] + w100 * luts[id100] + w110 * luts[id110] +
                                w101 * luts[id101] +  w111 * luts[id111]);
        }
}


int TriLinearBackwardLaucher(const float* luts, float* weight_grad, const float* image1, const float* image2, const float* image3, float* output_grad, const int luts_dim, const float binsize, const int width, const int height, const int batch) {
    const int kThreadsPerBlock = 1024;
    const int output_size = height * width * batch;
    cudaError_t err;


    TriLinearBackward<<<(output_size + kThreadsPerBlock - 1) / kThreadsPerBlock, kThreadsPerBlock, 0>>>(output_size, luts, weight_grad, image1, image2, image3, output_grad, luts_dim, binsize, width, height, batch);

    err = cudaGetLastError();
    if(cudaSuccess != err) {
        fprintf( stderr, "cudaCheckError() failed : %s\n", cudaGetErrorString( err ) );
        exit( -1 );
    }

    return 1;
}

int trilinear3d_backward_cuda(torch::Tensor luts, torch::Tensor weight_grad, torch::Tensor image1, torch::Tensor image2, torch::Tensor image3, torch::Tensor output_grad,
                             int luts_dim, float binsize, int width, int height, int batch)
{
    // Grab the input tensor
    float * luts_flat = luts.data_ptr<float>();
    float * weight_grad_flat = weight_grad.data_ptr<float>();
    float * image_flat1 = image1.data_ptr<float>();
    float * image_flat2 = image2.data_ptr<float>();
    float * image_flat3 = image3.data_ptr<float>();
    float * output_grad_flat = output_grad.data_ptr<float>();

    TriLinearBackwardLaucher(luts_flat, weight_grad_flat, image_flat1, image_flat2, image_flat3, output_grad_flat, luts_dim, binsize, width, height, batch);

    return 1;
}
