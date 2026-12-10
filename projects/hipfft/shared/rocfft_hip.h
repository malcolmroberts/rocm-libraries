// Copyright (C) 2023-2026 Advanced Micro Devices, Inc. All rights reserved.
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

#ifndef __ROCFFT_HIP_H__
#define __ROCFFT_HIP_H__

#include <atomic>
#include <cstddef>
#include <stdexcept>
#include <string>

// The client helpers are written against the HIP runtime.  Defining
// ROCFFT_CLIENTS_CUDA builds them on the CUDA runtime instead, with no
// HIP installation: this header then supplies the small subset of the
// HIP runtime they use on top of CUDA.  Anything not listed here is
// intentionally unsupported; extend this block when a helper starts
// using something new.
#ifdef ROCFFT_CLIENTS_CUDA

#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>

// Error handling
typedef cudaError_t         hipError_t;
static constexpr hipError_t hipSuccess      = cudaSuccess;
static constexpr hipError_t hipErrorUnknown = cudaErrorUnknown;
inline hipError_t           hipGetLastError()
{
    return cudaGetLastError();
}
inline const char* hipGetErrorName(hipError_t err)
{
    return cudaGetErrorName(err);
}

// Devices
static constexpr int hipInvalidDeviceId = -1;
inline hipError_t    hipGetDeviceCount(int* count)
{
    return cudaGetDeviceCount(count);
}
inline hipError_t hipGetDevice(int* device)
{
    return cudaGetDevice(device);
}
inline hipError_t hipSetDevice(int device)
{
    return cudaSetDevice(device);
}

// Only the properties that the helpers read are provided.  gcnArchName
// has no CUDA equivalent, so it carries the SM version (as HIP itself
// does on NVIDIA).
struct hipDeviceProp_t
{
    char   name[256];
    size_t totalGlobalMem;
    int    integrated;
    int    maxThreadsPerBlock;
    int    maxThreadsDim[3];
    int    maxGridSize[3];
    char   gcnArchName[256];
};

inline hipError_t hipGetDeviceProperties(hipDeviceProp_t* prop, int device)
{
    cudaDeviceProp cuda_prop;
    const auto     err = cudaGetDeviceProperties(&cuda_prop, device);
    if(err != cudaSuccess)
        return err;
    std::memset(prop, 0, sizeof(*prop));
    std::snprintf(prop->name, sizeof(prop->name), "%s", cuda_prop.name);
    prop->totalGlobalMem     = cuda_prop.totalGlobalMem;
    prop->integrated         = cuda_prop.integrated;
    prop->maxThreadsPerBlock = cuda_prop.maxThreadsPerBlock;
    for(int i = 0; i < 3; ++i)
    {
        prop->maxThreadsDim[i] = cuda_prop.maxThreadsDim[i];
        prop->maxGridSize[i]   = cuda_prop.maxGridSize[i];
    }
    std::snprintf(
        prop->gcnArchName, sizeof(prop->gcnArchName), "sm_%d%d", cuda_prop.major, cuda_prop.minor);
    return cudaSuccess;
}

// Memory
typedef cudaMemcpyKind         hipMemcpyKind;
static constexpr hipMemcpyKind hipMemcpyHostToDevice   = cudaMemcpyHostToDevice;
static constexpr hipMemcpyKind hipMemcpyDeviceToHost   = cudaMemcpyDeviceToHost;
static constexpr hipMemcpyKind hipMemcpyDeviceToDevice = cudaMemcpyDeviceToDevice;
inline hipError_t              hipMalloc(void** ptr, size_t size)
{
    return cudaMalloc(ptr, size);
}
inline hipError_t hipMallocManaged(void** ptr, size_t size)
{
    return cudaMallocManaged(ptr, size);
}
inline hipError_t hipFree(void* ptr)
{
    return cudaFree(ptr);
}
inline hipError_t hipHostMalloc(void** ptr, size_t size)
{
    return cudaMallocHost(ptr, size);
}
inline hipError_t hipHostFree(void* ptr)
{
    return cudaFreeHost(ptr);
}
inline hipError_t hipMemcpy(void* dst, const void* src, size_t size, hipMemcpyKind kind)
{
    return cudaMemcpy(dst, src, size, kind);
}

// Kernel launches (device-side input generation)
#define HIP_KERNEL_NAME(...) __VA_ARGS__
#define hipLaunchKernelGGL(kernel, grid, block, shmem, stream, ...) \
    kernel<<<grid, block, shmem, stream>>>(__VA_ARGS__)

#else

#include <hip/hip_runtime_api.h>

#endif

// exception for hip runtime error(s) specifically
struct hip_runtime_error : public std::runtime_error
{
    const hipError_t hip_error;
    hip_runtime_error(const std::string& info, hipError_t hip_status)
        : std::runtime_error::runtime_error(info)
        , hip_error(hip_status)
    {
        n_hip_failures++;
    }

    static inline size_t get_count()
    {
        return n_hip_failures;
    }

private:
    static inline std::atomic<size_t> n_hip_failures = 0;
};

class rocfft_scoped_device
{
public:
    static int device_count()
    {
        static int count = 0;
        if(count == 0)
        {
            const auto ret = hipGetDeviceCount(&count);
            if(ret != hipSuccess)
                throw hip_runtime_error("failed to get device count", ret);
        }
        return count;
    }

    static int current_device()
    {
        int        currentDevice = hipInvalidDeviceId;
        const auto ret           = hipGetDevice(&currentDevice);
        if(ret != hipSuccess)
            throw hip_runtime_error("failed to get HIP device", ret);
        return currentDevice;
    }

    rocfft_scoped_device(int device)
    {
        auto ret = hipGetDevice(&orig_device);
        if(ret != hipSuccess)
            throw hip_runtime_error("hipGetDevice failure", ret);

        ret = hipSetDevice(device);
        if(ret != hipSuccess)
            throw hip_runtime_error("hipSetDevice failure", ret);
    }
    ~rocfft_scoped_device()
    {
        (void)hipSetDevice(orig_device);
    }

    // not copyable or movable
    rocfft_scoped_device(const rocfft_scoped_device&)            = delete;
    rocfft_scoped_device(rocfft_scoped_device&&)                 = delete;
    rocfft_scoped_device& operator=(const rocfft_scoped_device&) = delete;

private:
    int orig_device;
};

#endif // __ROCFFT_HIP_H__
