// Copyright (C) 2016 - 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#ifndef HIPFFT_BENCH_H
#define HIPFFT_BENCH_H

#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// The bench drives the FFT library through an fft_params subclass and
// reaches the GPU runtime only through the few helpers declared in
// this header.  Both come in two flavors:
//
// - hipFFT on the HIP runtime (default);
// - cuFFT on the CUDA runtime (HIPFFT_BENCH_USE_CUFFT), built with
//   plain nvcc and no HIP installation, which leaves hipFFT's
//   marshalling out of the measurement.
#ifdef HIPFFT_BENCH_USE_CUFFT
#include "../cufft_params.h"
#include <cuda_runtime_api.h>
typedef cufft_params         bench_params;
typedef cudaError_t          gpu_error_t;
static constexpr gpu_error_t gpu_success = cudaSuccess;
#else
#include "../hipfft_params.h"
#include "hipfft/hipfft.h"
#include <hip/hip_runtime_api.h>
typedef hipfft_params        bench_params;
typedef hipError_t           gpu_error_t;
static constexpr gpu_error_t gpu_success = hipSuccess;
#endif

// This is used to either wrap a GPU runtime call, or to explicitly check a variable
// for an error condition.  If an error occurs, we throw.
// Note: std::runtime_error does not take unicode strings as input, so only strings
// supported
inline void
    gpu_V_Throw(gpu_error_t res, const std::string& msg, size_t lineno, const std::string& fileName)
{
    if(res != gpu_success)
    {
        std::stringstream tmp;
        tmp << "GPU_V_THROWERROR< ";
        tmp << res;
        tmp << " > (";
        tmp << fileName;
        tmp << " Line: ";
        tmp << lineno;
        tmp << "): ";
        tmp << msg;
        std::string errorm(tmp.str());
        std::cout << errorm << std::endl;
        throw std::runtime_error(errorm);
    }
}

#define GPU_V_THROW(_status, _message) gpu_V_Throw(_status, _message, __LINE__, __FILE__)

#ifdef HIPFFT_BENCH_USE_CUFFT

inline void copy_to_device(void* dst, const void* src, size_t bytes)
{
    GPU_V_THROW(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice), "cudaMemcpy failed");
}

inline void copy_to_host(void* dst, const void* src, size_t bytes)
{
    GPU_V_THROW(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy failed");
}

// Times work submitted to the default stream between start() and stop().
struct gpu_timer
{
    gpu_timer()
    {
        GPU_V_THROW(cudaEventCreate(&start_event), "cudaEventCreate failed");
        GPU_V_THROW(cudaEventCreate(&stop_event), "cudaEventCreate failed");
    }
    ~gpu_timer()
    {
        (void)cudaEventDestroy(start_event);
        (void)cudaEventDestroy(stop_event);
    }
    gpu_timer(const gpu_timer&)            = delete;
    gpu_timer& operator=(const gpu_timer&) = delete;

    void start()
    {
        GPU_V_THROW(cudaEventRecord(start_event), "cudaEventRecord failed");
    }
    void stop()
    {
        GPU_V_THROW(cudaEventRecord(stop_event), "cudaEventRecord failed");
        GPU_V_THROW(cudaEventSynchronize(stop_event), "cudaEventSynchronize failed");
    }
    // milliseconds between the last start() and stop()
    float elapsed_ms() const
    {
        float time = 0;
        GPU_V_THROW(cudaEventElapsedTime(&time, start_event, stop_event),
                    "cudaEventElapsedTime failed");
        return time;
    }

private:
    cudaEvent_t start_event = nullptr;
    cudaEvent_t stop_event  = nullptr;
};

#else

inline void copy_to_device(void* dst, const void* src, size_t bytes)
{
    GPU_V_THROW(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice), "hipMemcpy failed");
}

inline void copy_to_host(void* dst, const void* src, size_t bytes)
{
    GPU_V_THROW(hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost), "hipMemcpy failed");
}

// Times work submitted to the null stream between start() and stop().
struct gpu_timer
{
    gpu_timer()
    {
        GPU_V_THROW(hipEventCreate(&start_event), "hipEventCreate failed");
        GPU_V_THROW(hipEventCreate(&stop_event), "hipEventCreate failed");
    }
    ~gpu_timer()
    {
        (void)hipEventDestroy(start_event);
        (void)hipEventDestroy(stop_event);
    }
    gpu_timer(const gpu_timer&)            = delete;
    gpu_timer& operator=(const gpu_timer&) = delete;

    void start()
    {
        GPU_V_THROW(hipEventRecord(start_event), "hipEventRecord failed");
    }
    void stop()
    {
        GPU_V_THROW(hipEventRecord(stop_event), "hipEventRecord failed");
        GPU_V_THROW(hipEventSynchronize(stop_event), "hipEventSynchronize failed");
    }
    // milliseconds between the last start() and stop()
    float elapsed_ms() const
    {
        float time = 0;
        GPU_V_THROW(hipEventElapsedTime(&time, start_event, stop_event),
                    "hipEventElapsedTime failed");
        return time;
    }

private:
    hipEvent_t start_event = nullptr;
    hipEvent_t stop_event  = nullptr;
};

inline void lib_V_Throw(hipfftResult       res,
                        const std::string& msg,
                        size_t             lineno,
                        const std::string& fileName)
{
    if(res != HIPFFT_SUCCESS)
    {
        std::stringstream tmp;
        tmp << "LIB_V_THROWERROR< ";
        tmp << res;
        tmp << " > (";
        tmp << fileName;
        tmp << " Line: ";
        tmp << lineno;
        tmp << "): ";
        tmp << msg;
        std::string errorm(tmp.str());
        std::cout << errorm << std::endl;
        throw std::runtime_error(errorm);
    }
}

#define LIB_V_THROW(_status, _message) lib_V_Throw(_status, _message, __LINE__, __FILE__)

#endif

#endif // HIPFFT_BENCH_H
