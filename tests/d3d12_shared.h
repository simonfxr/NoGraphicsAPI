#pragma once

// HLSL reads an address as a byte offset and a buffer number.
#if defined(__cplusplus)
#include <NoGraphicsAPIUtility/shader_types.h>
typedef const void* address;
#else
typedef uint2 address;
typedef uint uint32;
#endif

struct D3D12TestRoot
{
    address input;
    address output;
    float4 tint;
    float2 scale;
    float2 offset;
    float depth;
    uint32 count;
    uint32 image;
    uint32 image_sampler;
};
