# D3D12 implementation

D3D12 implements the same GPU-pointer and descriptor-heap model as [Vulkan](vulkan-support.md) on Windows.
Select it with `-DNOGRAPHICSAPI_BACKEND=d3d12`; it needs no Vulkan SDK. `DeviceCaps::backend` tells an application
which shader code to supply. This page is also the reference for compilers that produce that code.

**The backend has run on a Radeon RX 6500 XT and on WARP, Microsoft's software device.** See [what is untested](#validation-and-what-is-untested).

## Requirements

Building needs Windows SDK 10.0.26100 or newer. `create_device` checks the following and names whatever the GPU, driver or
Windows version lacks. There is no fallback path.

| Requirement | Use |
| --- | --- |
| Feature level 12_0, Shader Model 6.6, resource binding tier 3 | Shaders index the descriptor heaps directly. |
| `ID3D12Device12`, enhanced barriers, relaxed format casting | Barriers without resources, texture layouts, `mutable_format` and `srgb_views`. |
| Resource heap tier 2 | One texture heap holds every kind of texture. |
| Unrestricted copy pitch | Tightly packed texture copies. |
| Inverted viewport height | Clip space with Y down, as on Vulkan. |
| Independent front and back stencil references | `StencilFaceState::reference`. |

Shaders that read a draw's base vertex or instance also need Shader Model 6.8.

## GPU addresses

D3D12 shaders cannot dereference GPU virtual addresses. An address here counts bytes, and its high half numbers a window of 4 GiB that has raw
buffer views:

| Bits | Contents |
| --- | --- |
| 63..32 | Window, 1..1023 |
| 31..0 | Byte offset in that window |

Null is zero. Adding a byte offset on the CPU works as on the other backends. In a root or any other structure an address occupies two
32-bit words, the offset first. The backend maps the window back to its buffer for copies, index buffers and indirect arguments.

Each GPU heap starts a window of its own. Views end with the heap, and at least 1 MiB of addresses after it belongs to no other. A shader that
overruns a heap by less reads zeros and writes nothing. Shaders and copies can read and write heaps of every memory type: `cpu_visible` and
`readback` heaps are the custom equivalents of D3D12 upload and readback heaps, which do not allow that. `gpu_upload` heaps are D3D12 GPU
upload heaps, video memory that the CPU writes directly. They need resizable BAR and driver support, which `DeviceCaps::gpu_upload` reports.
Without it they are `cpu_visible` heaps in system memory. `staging` always uses the same heap properties as `cpu_visible`.

A heap holds at most 4095 MiB, or 2047 MiB on WARP: views and heaps of 4 GiB, or 2 GiB on WARP, read zeros or remove the device.
`gpu_only` heaps can be larger on discrete GPUs with buffers over 4 GiB. With unified memory they fail with an error, because large heaps in
system memory can remove the device. They take as many consecutive windows as their size plus 1 MiB needs, so a 64-bit addition carries from
one into the next. Commands can use all of such a heap, also across windows. **Shaders cannot reach offsets `0xfff00000` to
`0xffffffff` of its windows**, the last MiB: reads return zero and writes are dropped. One access must not cross into the next window either.

Live heaps have at most 1023 windows together. A higher number would need descriptor slots beyond 2047, where textures start.

## Descriptor heaps

Every resource descriptor heap starts with views of all windows. The backend keeps them current when heaps are created or destroyed.

| Slot | Contents |
| --- | --- |
| `2 * n` | Raw buffer SRV of window `n` |
| `2 * n + 1` | Raw buffer UAV of window `n` |
| `2048 + i` | Texture slot `i`, sampled or storage |

Sampler slot `i` is slot `i` of the sampler heap, which holds at most 2048. Views of window zero and of destroyed heaps are null:
reads return zero and writes are dropped. A command buffer that binds no descriptor heaps still has the buffer views.

## Root ABI

One root signature serves all pipelines. It permits direct indexing of both descriptor heaps and has one parameter: two 32-bit constants at
`b0, space0`, the address of the root, offset first. They are zero for a null root. The backend copies no root contents.

Read the root through the SRV of its window. Roots and pointed-to data have C layout: scalars, vectors and row-major matrices align to their
4-byte components, addresses to 8 bytes. For any other pointer use the UAV if the shader may write that memory, else the SRV. From the
second window of a heap on, they are different buffers over the same memory, so without a barrier one need not see writes through the other.
Indices from a root or from memory are nonuniform:

```hlsl
struct Push { uint2 root; };
ConstantBuffer<Push> push : register(b0);

ByteAddressBuffer read(uint2 address) { return ResourceDescriptorHeap[NonUniformResourceIndex(address.y * 2)]; }

struct Root { uint2 vertices; uint texture_index; uint sampler_index; };
Root root = read(push.root).Load<Root>(push.root.x);
float3 position = asfloat(read(root.vertices).Load3(root.vertices.x + 12 * vertex));
Texture2D<float4> texture = ResourceDescriptorHeap[NonUniformResourceIndex(2048 + root.texture_index)];
```

## Shader code

`ShaderStage::code` is a DXIL container with one entry point; `entry_point` and `threadgroup_size` are ignored. The shared Slang helper and
`<NoGraphicsAPI/shader.slang>` do not target this ABI. The container needs either the validator's signature or the documented bypass hash.

- D3D12 links stages by register, so the vertex output and fragment input signatures must assign the same ones. Compilers that agree on a fixed
  assignment can build stages separately: put `SV_Position` in register 0 and location `n` in register `n + 1`, with semantic `V` and index `n`.
  Do not pair such a stage with one from a compiler that packs registers.
- Clip space has Y down and depth from 0 to 1, as on Vulkan. The backend flips the viewport. Shaders do not.
- `SV_VertexID` and `SV_InstanceID` exclude the draw's base. Add `SV_StartVertexLocation` and `SV_StartInstanceLocation` for the values that
  Vulkan's `VertexIndex` and `InstanceIndex` have.
- `SV_Position.w` in a fragment shader is `w`. Vulkan's `FragCoord.w` is `1 / w`.

## Synchronization

Barriers become one global enhanced barrier. D3D12 scopes cover only the stages they name, so the backend adds the logically earlier and later
ones: any raster stage means whole draws, and indirect arguments precede draws and dispatches. Global barriers cannot name depth-stencil
accesses; a barrier with one uses the common access, which is broader.

Textures keep a layout that allows sampling, storage access and copies, and change it only around render passes. An attachment is therefore not
readable as a texture inside its own pass, not even read-only depth. Suspended passes keep their attachment layouts.

## Pipelines and commands

D3D12 bakes depth and stencil state into pipelines. Each `PSO` keeps a variant per state; the first draw with a new state compiles one, which
can stall recording. Lookup does not lock. Constant depth bias rounds to an integer. Inverted depth ranges need an optional feature and are
asserted.

Indirect draws use one `ExecuteIndirect` if they are contiguous. Another stride records one per draw.
A resolve covers whole attachments, which must match the render area.

## Queues, formats and presentation

The device has one general queue. Requests for compute-only or copy-only queues and mesh pipelines fail with a message;
`DeviceCaps::mesh_shaders` and `indirect_mesh_draw` are false. D3D12 has 24-bit depth only together with stencil: `d24_unorm` leaves that plane unused, and
`sampled_depth` is `d32_float`. sRGB R8 and RG8, `r5g5b5a1_unorm`, `bgra8_uint`, `s8_uint`, ETC2 and ASTC formats are unsupported.

Presentation uses a flip-model swapchain of at least three images with a frame latency waitable object. `immediate` needs tearing support,
`adaptive` is unavailable, and `set_present_interval()` returns false. `rgba16_float` requires `ColorSpace::extended_srgb_linear`.

## Validation and what is untested

Set `NGA_D3D12_DEBUG=1` for the debug layer or `2` to add GPU-based validation, which needs the Windows *Graphics Tools* feature. Messages go
to the error callback, or to stderr without one. CTest runs `test_d3d12` both ways, on the default GPU and on WARP. It needs
`dxc`, found on `PATH` or given as `NOGRAPHICSAPI_DXC`.

The tests pass on a Radeon RX 6500 XT (driver 32.0.21045) and on WARP. Applications have run on the Radeon with correct pictures and in a
window with the `fifo`, `mailbox` and `immediate` modes, but only before heaps could exceed 4 GiB. WARP does not reorder work and passes the
tests even without global barriers, so missing or too narrow ones can go unnoticed there.

Untested: other vendors' drivers, and GPUs with more than 4 GiB of video memory or with unified memory. The Radeon has 4 GiB, so the test
heap of 5 GiB does not fit into its video memory. It reports no GPU upload heaps, so these have run only on WARP.
