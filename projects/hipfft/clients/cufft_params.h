// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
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

#ifndef CUFFT_PARAMS_H
#define CUFFT_PARAMS_H

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime_api.h>
#include <cufft.h>
#include <cufftXt.h>

// fft_params and gpubuf are shared client helpers written against the
// HIP runtime; in a cuFFT build they are compiled against the CUDA
// stand-ins in bench/cuda_compat.
#include "../shared/client_data_layout_helpers.h"
#include "../shared/fft_params.h"
#include "../shared/gpubuf.h"

inline fft_status fft_status_from_cufft(const cufftResult val)
{
    switch(val)
    {
    case CUFFT_SUCCESS:
        return fft_status_success;
    case CUFFT_INVALID_TYPE:
    case CUFFT_INVALID_VALUE:
    case CUFFT_INVALID_SIZE:
    case CUFFT_INCOMPLETE_PARAMETER_LIST:
    case CUFFT_INVALID_DEVICE:
    case CUFFT_NOT_IMPLEMENTED:
    case CUFFT_NOT_SUPPORTED:
        return fft_status_invalid_arg_value;
    case CUFFT_NO_WORKSPACE:
        return fft_status_invalid_work_buffer;
    case CUFFT_INVALID_PLAN:
    case CUFFT_ALLOC_FAILED:
    case CUFFT_INTERNAL_ERROR:
    case CUFFT_EXEC_FAILED:
    case CUFFT_SETUP_FAILED:
    case CUFFT_UNALIGNED_DATA:
    case CUFFT_PARSE_ERROR:
    default:
        return fft_status_failure;
    }
}

inline std::string cufft_result_string(const cufftResult val)
{
    switch(val)
    {
    case CUFFT_SUCCESS:
        return "CUFFT_SUCCESS (0)";
    case CUFFT_INVALID_PLAN:
        return "CUFFT_INVALID_PLAN (1)";
    case CUFFT_ALLOC_FAILED:
        return "CUFFT_ALLOC_FAILED (2)";
    case CUFFT_INVALID_TYPE:
        return "CUFFT_INVALID_TYPE (3)";
    case CUFFT_INVALID_VALUE:
        return "CUFFT_INVALID_VALUE (4)";
    case CUFFT_INTERNAL_ERROR:
        return "CUFFT_INTERNAL_ERROR (5)";
    case CUFFT_EXEC_FAILED:
        return "CUFFT_EXEC_FAILED (6)";
    case CUFFT_SETUP_FAILED:
        return "CUFFT_SETUP_FAILED (7)";
    case CUFFT_INVALID_SIZE:
        return "CUFFT_INVALID_SIZE (8)";
    case CUFFT_UNALIGNED_DATA:
        return "CUFFT_UNALIGNED_DATA (9)";
    case CUFFT_INCOMPLETE_PARAMETER_LIST:
        return "CUFFT_INCOMPLETE_PARAMETER_LIST (10)";
    case CUFFT_INVALID_DEVICE:
        return "CUFFT_INVALID_DEVICE (11)";
    case CUFFT_PARSE_ERROR:
        return "CUFFT_PARSE_ERROR (12)";
    case CUFFT_NO_WORKSPACE:
        return "CUFFT_NO_WORKSPACE (13)";
    case CUFFT_NOT_IMPLEMENTED:
        return "CUFFT_NOT_IMPLEMENTED (14)";
    case CUFFT_NOT_SUPPORTED:
        return "CUFFT_NOT_SUPPORTED (16)";
    default:
        return "unknown cufftResult (" + std::to_string(static_cast<int>(val)) + ")";
    }
}

// FFT parameters that plan and execute with cuFFT directly, bypassing
// hipFFT.  This lets hipfft-bench measure cuFFT itself rather than
// hipFFT's marshalling on top of it.
//
// Unlike hipfft_params, which rotates through hipFFT's many plan
// creation and execution entry points for test coverage, this class
// deliberately uses a single path: cufftCreate + cufftXtMakePlanMany
// and cufftXtExec.  Those entry points cover every precision
// (including half) and every advanced data layout the bench can
// request.
class cufft_params : public fft_params
{
public:
    cufftHandle plan         = 0;
    bool        plan_created = false;
    // token of the configuration that the current plan was created for
    std::string current_token;

    cudaDataType inputType     = CUDA_C_32F;
    cudaDataType outputType    = CUDA_C_32F;
    cudaDataType executionType = CUDA_C_32F;

    int direction = CUFFT_FORWARD;

    std::vector<long long int> ll_length;

    // size in bytes of the work area the current plan requires
    size_t worksize = 0;
    // work area owned by this object when cuFFT auto-allocation is
    // disabled (auto_allocate == fft_auto_allocation_off)
    gpubuf workarea;

    cufft_params() = default;

    cufft_params(const fft_params& p)
        : fft_params(p)
    {
    }

    // The plan handle and work area are not shareable, so neither
    // copying nor moving a cufft_params is allowed.
    cufft_params(const cufft_params&)            = delete;
    cufft_params& operator=(const cufft_params&) = delete;
    cufft_params(cufft_params&&)                 = delete;
    cufft_params& operator=(cufft_params&&)      = delete;

    ~cufft_params()
    {
        free();
    }

    void free()
    {
        if(plan_created)
        {
            (void)cufftDestroy(plan);
            plan_created = false;
        }
        workarea.free();
        worksize = 0;
        current_token.clear();
    }

    void validate_fields() const override
    {
        validate_brick_volume();

        auto is_nonzero = [](size_t offset) { return offset != 0; };
        if(std::any_of(ioffset.begin(), ioffset.end(), is_nonzero)
           || std::any_of(ooffset.begin(), ooffset.end(), is_nonzero))
            throw std::runtime_error("cuFFT does not support non-zero offsets");

        if(multiGPU > 1)
            throw std::runtime_error(
                "library-decomposed multi-GPU transforms are not supported when calling "
                "cuFFT directly");
        if(mp_lib != fft_mp_lib_none)
            throw std::runtime_error(
                "multi-process transforms are not supported when calling cuFFT directly");
        if(!ifields.empty() || !ofields.empty())
            throw std::runtime_error(
                "user-decomposed fields are not supported when calling cuFFT directly");
        if(run_callbacks != fft_callback_type_none)
            throw std::runtime_error("callbacks are not supported when calling cuFFT directly");
        if(scale_factor != 1.0)
            throw std::runtime_error("cuFFT does not support result scaling");
    }

    // Report the per-device VRAM required by the transform: the I/O
    // buffers plus the work area cuFFT asks for.  The work area size
    // is read from a throwaway plan created with auto-allocation
    // disabled, so nothing is allocated on the device here.
    std::vector<size_t> vram_footprint() override
    {
        auto footprint = fft_params::io_vram_footprint();

        const auto setup_status = setup_structs();
        if(setup_status != fft_status_success)
            throw std::runtime_error("cuFFT plan setup failed while probing work area size "
                                     "(fft_status: "
                                     + std::to_string(setup_status) + ")");

        cufftHandle probe_plan = 0;
        cufftResult ret        = cufftCreate(&probe_plan);
        if(ret != CUFFT_SUCCESS)
            throw std::runtime_error("cufftCreate failed while probing work area size: "
                                     + cufft_result_string(ret));

        size_t probe_worksize = 0;
        ret                   = cufftSetAutoAllocation(probe_plan, 0);
        if(ret == CUFFT_SUCCESS)
            ret = make_plan(probe_plan, &probe_worksize);
        (void)cufftDestroy(probe_plan);

        if(ret != CUFFT_SUCCESS)
            throw std::runtime_error("cuFFT plan creation failed while probing work area size: "
                                     + cufft_result_string(ret));

        footprint.at(rocfft_scoped_device::current_device()) += probe_worksize;
        return footprint;
    }

    fft_status create_plan() override
    {
        // reuse the current plan if it already matches this configuration
        if(plan_created && current_token == token())
            return fft_status_success;
        free();

        const auto setup_status = setup_structs();
        if(setup_status != fft_status_success)
            return setup_status;

        cufftResult ret = cufftCreate(&plan);
        if(ret != CUFFT_SUCCESS)
            return fft_status_from_cufft(ret);
        plan_created = true;

        const bool manage_workarea = auto_allocate == fft_auto_allocation_off;
        if(manage_workarea)
        {
            ret = cufftSetAutoAllocation(plan, 0);
            if(ret != CUFFT_SUCCESS)
                return fft_status_from_cufft(ret);
        }

        ret = make_plan(plan, &worksize);
        // Like the hipFFT path, report an allocation failure through a
        // dedicated exception: the problem does not fit on the GPU,
        // which is not the same as a plan creation bug.
        if(ret == CUFFT_ALLOC_FAILED)
            throw fft_params::work_buffer_alloc_failure(
                "cuFFT plan creation failed due to allocation failure", worksize);
        if(ret != CUFFT_SUCCESS)
            return fft_status_from_cufft(ret);

        if(manage_workarea && worksize > 0)
        {
            const cudaError_t alloc_ret = workarea.alloc(worksize);
            if(alloc_ret != cudaSuccess)
                throw fft_params::work_buffer_alloc_failure(
                    "work area allocation failed", worksize, alloc_ret);
            ret = cufftSetWorkArea(plan, workarea.data());
            if(ret != CUFFT_SUCCESS)
                return fft_status_from_cufft(ret);
        }

        current_token = token();
        return fft_status_success;
    }

    cufftResult set_stream(cudaStream_t stream)
    {
        if(!plan_created)
            throw std::runtime_error("Plan must be created before setting a desired stream");
        return cufftSetStream(plan, stream);
    }

    fft_status execute(void** in, void** out) override
    {
        return execute(in[0], out[0]);
    }

    fft_status execute(void* ibuffer, void* obuffer)
    {
        if(!plan_created)
            return fft_status_failure;
        return fft_status_from_cufft(cufftXtExec(
            plan, ibuffer, placement == fft_placement_inplace ? ibuffer : obuffer, direction));
    }

private:
    // cuFFT ignores the elementary strides when inembed and onembed
    // are null, which is what the 'true' template argument expresses.
    using cufft_ionembed_t = ionembed_t<long long int, true>;

    struct advanced_layout_args
    {
        cufft_ionembed_t io_nembed;
        long long int    istride_arg = 1;
        long long int    ostride_arg = 1;
        long long int    idist_arg   = 0;
        long long int    odist_arg   = 0;
    };

    // Convert the generalized strides and distances of this object
    // into cuFFT's advanced data layout arguments.  Throws an
    // ionembed_exception if the strides cannot be expressed that way.
    advanced_layout_args get_advanced_layout_args() const
    {
        // Always pass explicit inembed/onembed: a benchmark wants one
        // deterministic plan description, not the API coverage that
        // hipfft_params gets by sometimes passing nullptr.
        advanced_layout_args ret;
        ret.io_nembed
            = cufft_ionembed_t(istride, ostride, length, transform_type, placement, false, false);
        ret.istride_arg = ret.io_nembed.get_elementary_stride(fft_io::fft_io_in);
        ret.ostride_arg = ret.io_nembed.get_elementary_stride(fft_io::fft_io_out);
        ret.idist_arg   = static_cast<long long int>(idist);
        ret.odist_arg   = static_cast<long long int>(odist);
        return ret;
    }

    fft_status setup_structs()
    {
        direction = is_forward() ? CUFFT_FORWARD : CUFFT_INVERSE;

        cudaDataType real_type    = CUDA_R_32F;
        cudaDataType complex_type = CUDA_C_32F;
        switch(precision)
        {
        case fft_precision_half:
            real_type    = CUDA_R_16F;
            complex_type = CUDA_C_16F;
            break;
        case fft_precision_single:
            real_type    = CUDA_R_32F;
            complex_type = CUDA_C_32F;
            break;
        case fft_precision_double:
            real_type    = CUDA_R_64F;
            complex_type = CUDA_C_64F;
            break;
        default:
            throw std::runtime_error("Invalid precision");
        }
        // execution type is always complex, matching the precision
        executionType = complex_type;

        switch(transform_type)
        {
        case fft_transform_type_complex_forward:
        case fft_transform_type_complex_inverse:
            inputType  = complex_type;
            outputType = complex_type;
            break;
        case fft_transform_type_real_forward:
            inputType  = real_type;
            outputType = complex_type;
            break;
        case fft_transform_type_real_inverse:
            inputType  = complex_type;
            outputType = real_type;
            break;
        default:
            throw std::runtime_error("Invalid transform type");
        }

        ll_length.assign(length.begin(), length.end());

        try
        {
            (void)get_advanced_layout_args();
        }
        catch(const ionembed_exception&)
        {
            // cuFFT can't do strides that aren't {i,o}nembed-compatible
            return fft_status_invalid_strides;
        }
        return fft_status_success;
    }

    // Initialize a plan handle for this object's configuration.  On
    // success, *worksize_out holds the work area size in bytes.
    cufftResult make_plan(cufftHandle handle, size_t* worksize_out)
    {
        auto layout_args = get_advanced_layout_args();
        return cufftXtMakePlanMany(
            handle,
            static_cast<int>(dim()),
            ll_length.data(),
            const_cast<long long int*>(layout_args.io_nembed.get_nembed(fft_io::fft_io_in)),
            layout_args.istride_arg,
            layout_args.idist_arg,
            inputType,
            const_cast<long long int*>(layout_args.io_nembed.get_nembed(fft_io::fft_io_out)),
            layout_args.ostride_arg,
            layout_args.odist_arg,
            outputType,
            static_cast<long long int>(nbatch),
            worksize_out,
            executionType);
    }
};

#endif // CUFFT_PARAMS_H
