// The ABI of docs/d3d12-support.md by hand.
#include "d3d12_shared.h"

struct Push { address root; };
ConstantBuffer<Push> push : register(b0);

ByteAddressBuffer read(address a) { return ResourceDescriptorHeap[NonUniformResourceIndex(a.y * 2)]; }
RWByteAddressBuffer write(address a) { return ResourceDescriptorHeap[NonUniformResourceIndex(a.y * 2 + 1)]; }
D3D12TestRoot root() { return read(push.root).Load<D3D12TestRoot>(push.root.x); }

struct Varyings { float4 position : SV_Position; float2 uv : V0; };

// input: a table of addresses, each of an array in some other buffer.
[numthreads(1, 1, 1)] void chain(uint3 id : SV_DispatchThreadID)
{
    const D3D12TestRoot r = root();
    uint sum = 0;
    for (uint i = 0; i < r.count; ++i)
    {
        const uint2 values = read(r.input).Load2(r.input.x + 8 * i);
        sum += read(values).Load(values.x + 4 * id.x);
    }
    write(r.output).Store(r.output.x + 4 * id.x, sum);
}

// Loads through one pointer in steps of 1 GiB. The addition carries into the window number.
[numthreads(1, 1, 1)] void walk(uint3 id : SV_DispatchThreadID)
{
    const D3D12TestRoot r = root();
    const uint offset = id.x << 30;
    address a = r.input;
    a.x += offset;
    a.y += a.x < offset;
    write(r.output).Store(r.output.x + 4 * id.x, read(a).Load(a.x));
}

// Two draws, 32 bytes apart, then an indexed draw and a dispatch.
[numthreads(1, 1, 1)] void arguments()
{
    const D3D12TestRoot r = root();
    RWByteAddressBuffer o = write(r.output);
    o.Store4(r.output.x, uint4(3, 1, 0, 0));
    o.Store4(r.output.x + 32, uint4(3, 1, 3, 0));
    o.Store4(r.output.x + 64, uint4(3, 1, 3, 0));
    o.Store(r.output.x + 80, 0);
    o.Store3(r.output.x + 96, uint3(r.count, 1, 1));
}

[numthreads(8, 8, 1)] void storage(uint3 id : SV_DispatchThreadID)
{
    RWTexture2D<float4> image = ResourceDescriptorHeap[2048 + root().image];
    image[id.xy] = float4(id.xy / 255.0, 0, 1);
}

// output: one uint4 with the texel of each requested load.
[numthreads(1, 1, 1)] void load3d(uint3 id : SV_DispatchThreadID)
{
    const D3D12TestRoot r = root();
    Texture3D<float4> image = ResourceDescriptorHeap[2048 + r.image];
    write(r.output).Store(r.output.x + 4 * id.x, uint(image[uint3(id.x & 3, 0, id.x >> 2)].x * 255 + 0.5));
}

[numthreads(1, 1, 1)] void load_stencil(uint3 id : SV_DispatchThreadID)
{
    const D3D12TestRoot r = root();
    Texture2D<uint4> image = ResourceDescriptorHeap[2048 + r.image];
    write(r.output).Store(r.output.x + 4 * id.x, image[uint2(id.x, 0)].x);
}

// Positions are float2 at input, uv follows the unscaled position.
Varyings pull(uint vertex, uint instance)
{
    const D3D12TestRoot r = root();
    const float2 p = asfloat(read(r.input).Load2(r.input.x + 8 * vertex));
    Varyings o;
    o.position = float4(p * r.scale + r.offset + float2(instance, 0), r.depth, 1);
    o.uv = p * 0.5 + 0.5;
    return o;
}
Varyings vertex(uint v : SV_VertexID, uint i : SV_InstanceID) { return pull(v, i); }
Varyings vertex_base(uint v : SV_VertexID, uint i : SV_InstanceID, uint first : SV_StartVertexLocation, uint first_instance : SV_StartInstanceLocation)
{
    return pull(v + first, i + first_instance);
}

float4 tint() : SV_Target0 { return root().tint; }
float4 face(bool front : SV_IsFrontFace) : SV_Target0 { return front ? float4(0, 1, 0, 1) : float4(1, 0, 0, 1); }
float4 sampled(Varyings i) : SV_Target0
{
    const D3D12TestRoot r = root();
    Texture2D<float4> image = ResourceDescriptorHeap[2048 + r.image];
    SamplerState s = SamplerDescriptorHeap[r.image_sampler];
    return image.SampleLevel(s, i.uv, 0);
}

// Neither reads a root.
float4 screen(uint v : SV_VertexID) : SV_Position { return float4(float2(v == 1 ? 3 : -1, v == 2 ? 3 : -1), 0.5, 1); }
float4 white() : SV_Target0 { return 1; }
