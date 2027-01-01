#include <NoGraphicsAPI/NoGraphicsAPI.hpp>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d12.h>
#include <d3d12sdklayers.h>
#include <dxgi1_6.h>

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Keep assert expressions type-checked in release without evaluating them.
#if defined(NDEBUG)
#undef assert
#define assert(expression) ((void)sizeof(static_cast<bool>(expression)))
#endif

#if defined(__clang__)
// Omitted fields of a D3D12 description are zero.
#pragma clang diagnostic ignored "-Wmissing-designated-field-initializers"
#endif

// D3D12 shaders cannot dereference GPU virtual addresses. Ours count bytes, and bits 63..32 number a window of 4 GiB. Each GPU heap has a window
// of its own, a larger one several in a row. Slots 2n and 2n + 1 of every resource descriptor heap hold the raw SRV and UAV of window n; texture
// slot i is descriptor 2048 + i. The only root parameter is the root record's address, at b0.

namespace gpu
{

namespace
{

thread_local ErrorCallback error_callback = nullptr;

constexpr uint32 max_windows = 1024; // Window zero holds the null address. More would move the texture slots.
constexpr uint32 buffer_descriptor_count = 2 * max_windows;
constexpr uint64 window_size = uint64{1} << 32;
constexpr uint32 max_color_attachments = 8;
constexpr uint32 max_swapchain_images = 8;
constexpr uint32 format_count = static_cast<uint32>(Format::undefined);

} // namespace

struct Window
{
    // Commands and the UAV use the heap's buffer, from the offset on.
    ID3D12Resource* buffer = nullptr;
    uint64 offset = 0;
    D3D12_GPU_VIRTUAL_ADDRESS address = 0;
    // A raw SRV cannot start 4 GiB into a buffer. Further windows of a heap have another one there, over the same memory.
    ID3D12Resource* srv_buffer = nullptr;
};

struct Swapchain;

struct Device
{
    IDXGIFactory6* factory = nullptr;
    ID3D12Device12* device = nullptr;
    ID3D12InfoQueue* info_queue = nullptr;
    SRWLOCK message_lock = SRWLOCK_INIT;
    ID3D12CommandQueue* queue = nullptr;
    ID3D12Fence* idle_fence = nullptr;
    uint64 idle_value = 0;
    ID3D12RootSignature* root_signature = nullptr;
    ID3D12CommandSignature* draw_signature = nullptr;
    ID3D12CommandSignature* draw_indexed_signature = nullptr;
    ID3D12CommandSignature* dispatch_signature = nullptr;
    D3D12_HEAP_PROPERTIES heap_properties[5]{}; // By MemoryType.
    uint64 view_size = 0; // Shaders reach this much of each window.
    uint64 max_heap_size = 0; // Without a CPU mapping. Others are limited to view_size.
    uint32 resource_stride = 0;
    uint32 sampler_stride = 0;
    uint32 render_target_stride = 0;
    uint32 timestamp_query_count = 0;
    uint64 multisample_alignment = 0;
    bool inverted_depth_range = false;
    // Guards windows and the buffer descriptors at the start of every resource heap, not recording.
    SRWLOCK heap_lock = SRWLOCK_INIT;
    Window windows[max_windows]{};
    ID3D12DescriptorHeap* buffer_descriptors = nullptr;
    TextureDescriptorHeap* texture_heaps = nullptr;
    TextureDescriptorHeap* default_textures = nullptr; // Bound when the application binds none.
    SamplerDescriptorHeap* default_samplers = nullptr;
    uint32 format_usages[format_count]{};
    char name[256]{};
    DeviceCaps caps;
    Swapchain* swapchain = nullptr;
};

struct GpuHeapOwner
{
    Device* state = nullptr;
    ID3D12Heap* memory = nullptr;
    ID3D12Resource* buffer = nullptr;
    uint32 window = 0; // Zero until it has some.
    uint32 window_count = 0;
};

struct TextureHeapOwner
{
    Device* state = nullptr;
    ID3D12Heap* heap = nullptr;
};

// Shader-visible heaps cannot be a copy source. Descriptors are written to the CPU heap first.
struct TextureDescriptorHeap
{
    Device* state = nullptr;
    ID3D12DescriptorHeap* cpu = nullptr;
    ID3D12DescriptorHeap* gpu = nullptr;
    uint32 capacity = 0;
    TextureDescriptorHeap* previous = nullptr;
    TextureDescriptorHeap* next = nullptr;
};

struct SamplerDescriptorHeap
{
    Device* state = nullptr;
    ID3D12DescriptorHeap* cpu = nullptr;
    ID3D12DescriptorHeap* gpu = nullptr;
    uint32 capacity = 0;
};

struct TimelineSemaphore
{
    Device* state = nullptr;
    ID3D12Fence* fence = nullptr;
};

struct FragmentQueries
{
    Device* state = nullptr;
    ID3D12QueryHeap* heap = nullptr;
    ID3D12Resource* results = nullptr;
    const D3D12_QUERY_DATA_PIPELINE_STATISTICS* mapped = nullptr;
    uint32 count = 0;
};

struct Texture
{
    Device* state = nullptr;
    ID3D12Resource* resource = nullptr;
    uint32x3 extent = {};
    uint32 mip_levels = 1;
    uint32 layer_count = 1;
    uint32 sample_count = 1;
    TextureType type = TextureType::two_d;
    Format format = Format::rgba8_unorm;
    TextureUsage usage = TextureUsage::sampled;
    // Textures have no layout in the API. Between render passes they keep one that allows sampling, storage access and copies.
    D3D12_BARRIER_LAYOUT layout = D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON;
};

struct RenderView
{
    const Texture* texture = nullptr;
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    uint32 mip_level = 0;
    uint32 slice = 0;
    uint32 width = 0;
    uint32 height = 0;
};

struct Swapchain
{
    HWND window = nullptr;
    IDXGISwapChain4* handle = nullptr;
    HANDLE frame_latency = nullptr; // Released once per completed present.
    Texture images[max_swapchain_images]{};
    RenderView render_views[max_swapchain_images]{};
    uint32 image_count = 0;
    uint32 width = 0;
    uint32 height = 0;
    Format format = Format::bgra8_srgb;
    ColorSpace color_space = ColorSpace::srgb;
    PresentMode present_mode = PresentMode::fifo;
    bool tearing = false;
    uint32 releases = 1; // To take from frame_latency before the next frame.
    uint32 max_latency = 0;
    uint64 last_present_id = 0;
    bool acquired = false;
};

// D3D12 bakes depth and stencil state into the pipeline. The first use of a new state creates another variant.
struct PSOVariant
{
    ID3D12PipelineState* pipeline = nullptr;
    uint64 depth_stencil = 0;
    PSOVariant* next = nullptr;
};

struct PSO
{
    Device* state = nullptr;
    bool compute = false;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{};
    byte* code = nullptr;
    uint64 depth_stencil_mask = 0; // State that applies to the attachment formats.
    // Lookups do not lock. Variants are immutable once published and live as long as the PSO.
    mutable SRWLOCK lock = SRWLOCK_INIT;
    mutable PSOVariant* variants = nullptr;
};

struct CommandBuffer
{
    Device* state = nullptr;
    CommandBuffer* next = nullptr;
    ID3D12CommandAllocator* allocator = nullptr;
    ID3D12GraphicsCommandList8* list = nullptr;
    ID3D12DescriptorHeap* render_targets = nullptr;
    ID3D12DescriptorHeap* depth_target = nullptr;
    ID3D12QueryHeap* timestamp_heap = nullptr;
    ID3D12Resource* timestamp_results = nullptr;
    const uint64* timestamps = nullptr;
    uint64** timestamp_destinations = nullptr;
    uint32 timestamp_count = 0;
    bool used = false;
    bool recording = false;
    bool submitted = false;
    // Scopes of the pending barrier.
    Stage before = Stage::none;
    Stage after = Stage::none;
    Access before_access = Access::none;
    Access after_access = Access::none;
    ID3D12DescriptorHeap* heaps[2]{};
    bool heaps_changed = false;
    const PSO* pso = nullptr;
    uint64 depth_stencil = 0;
    bool pipeline_changed = false;
    // Attachments of the current render pass. Their layouts are restored when it ends.
    uint32 color_count = 0;
    const RenderView* colors[max_color_attachments]{};
    const RenderView* resolves[max_color_attachments]{};
    bool discard_color[max_color_attachments]{};
    const RenderView* depth = nullptr;
    bool discard_depth = false;
    bool discard_stencil = false;
    bool suspending = false;
    // Contiguous fragment queries that ended in this pass and are not yet resolved.
    FragmentQueries* queries = nullptr;
    uint32 first_query = 0;
    uint32 query_count = 0;
};

struct CommandPool
{
    Device* state = nullptr;
    CommandBuffer* first = nullptr;
    CommandBuffer* last = nullptr;
    CommandBuffer* next_buffer = nullptr;
};

namespace
{

void release(IUnknown* object) noexcept
{
    if (object) object->Release();
}

template<typename T>
constexpr bool has_flag(T value, T flag)
{
    using U = __underlying_type(T);
    return (static_cast<U>(value) & static_cast<U>(flag)) != 0;
}

// The error callback belongs to the calling thread, so take stored messages from there instead of registering a callback with D3D12.
// Without a callback they go to stderr, like Vulkan's.
void report_messages(const Device* device) noexcept
{
    if (!device->info_queue) return;
    SRWLOCK* lock = const_cast<SRWLOCK*>(&device->message_lock);
    AcquireSRWLockExclusive(lock);
    const uint64 count = device->info_queue->GetNumStoredMessages();
    for (uint64 index = 0; index < count; ++index)
    {
        SIZE_T size = 0;
        if (FAILED(device->info_queue->GetMessage(index, nullptr, &size))) continue;
        D3D12_MESSAGE* message = static_cast<D3D12_MESSAGE*>(malloc(size));
        if (SUCCEEDED(device->info_queue->GetMessage(index, message, &size)))
        {
            if (error_callback) error_callback(message->pDescription, false);
            else fprintf(stderr, "NoGraphicsAPI validation: %s\n", message->pDescription);
        }
        free(message);
    }
    device->info_queue->ClearStoredMessages();
    ReleaseSRWLockExclusive(lock);
}

void report_failure(HRESULT result, const char* operation, bool fatal, uint64 byte_count = 0) noexcept
{
    if (!error_callback) return;
    const char* reason = "graphics driver error";
    switch (result)
    {
    case E_OUTOFMEMORY: reason = "not enough system or GPU memory"; break;
    case E_INVALIDARG: reason = "invalid argument or shader"; break;
    case E_NOINTERFACE: reason = "required D3D12 interface unavailable"; break;
    case DXGI_ERROR_DEVICE_REMOVED: reason = "graphics device removed"; break;
    case DXGI_ERROR_DEVICE_HUNG: reason = "graphics device hung"; break;
    case DXGI_ERROR_DEVICE_RESET: reason = "graphics device reset"; break;
    case DXGI_ERROR_DRIVER_INTERNAL_ERROR: reason = "internal graphics driver error"; break;
    case DXGI_ERROR_UNSUPPORTED: reason = "required graphics feature unavailable"; break;
    default: break;
    }
    char message[512];
    if (byte_count)
        snprintf(message, sizeof(message), "%s failed: %s (HRESULT 0x%08lx, %.2f MiB requested).", operation, reason, result,
                 double(byte_count) / (1024.0 * 1024.0));
    else
        snprintf(message, sizeof(message), "%s failed: %s (HRESULT 0x%08lx).", operation, reason, result);
    error_callback(message, fatal);
}

[[nodiscard]] Error error_from_hr(const Device* device, HRESULT result, const char* operation, uint64 byte_count = 0) noexcept
{
    report_messages(device);
    if (SUCCEEDED(result)) return Error::none;
    report_failure(result, operation, false, byte_count);
    switch (result)
    {
    case E_OUTOFMEMORY: return Error::out_of_memory;
    case DXGI_ERROR_DEVICE_REMOVED:
    case DXGI_ERROR_DEVICE_HUNG:
    case DXGI_ERROR_DEVICE_RESET:
    case DXGI_ERROR_DRIVER_INTERNAL_ERROR: return Error::device_lost;
    case E_NOINTERFACE:
    case DXGI_ERROR_UNSUPPORTED: return Error::unsupported;
    default: return Error::driver_error;
    }
}

void require_hr(const Device* device, HRESULT result, const char* operation) noexcept
{
    report_messages(device);
    if (SUCCEEDED(result)) return;
    if (result == DXGI_ERROR_DEVICE_REMOVED && FAILED(device->device->GetDeviceRemovedReason())) result = device->device->GetDeviceRemovedReason();
    report_failure(result, operation, true);
    assert(false && "unexpected D3D12 failure");
    abort();
}

// The view format. Depth formats name the depth-stencil view.
constexpr DXGI_FORMAT to_dxgi(Format format) noexcept
{
    switch (format)
    {
    case Format::rgba8_srgb: return DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
    case Format::bgra8_srgb: return DXGI_FORMAT_B8G8R8A8_UNORM_SRGB;
    case Format::rgba4_unorm: return DXGI_FORMAT_A4B4G4R4_UNORM;
    case Format::r5g6b5_unorm: return DXGI_FORMAT_B5G6R5_UNORM;
    case Format::r8_unorm: return DXGI_FORMAT_R8_UNORM;
    case Format::rg8_unorm: return DXGI_FORMAT_R8G8_UNORM;
    case Format::rgba8_unorm: return DXGI_FORMAT_R8G8B8A8_UNORM;
    case Format::bgra8_unorm: return DXGI_FORMAT_B8G8R8A8_UNORM;
    case Format::r16_unorm: return DXGI_FORMAT_R16_UNORM;
    case Format::rg16_unorm: return DXGI_FORMAT_R16G16_UNORM;
    case Format::rgba16_unorm: return DXGI_FORMAT_R16G16B16A16_UNORM;
    case Format::r8_uint: return DXGI_FORMAT_R8_UINT;
    case Format::rg8_uint: return DXGI_FORMAT_R8G8_UINT;
    case Format::rgba8_uint: return DXGI_FORMAT_R8G8B8A8_UINT;
    case Format::r16_uint: return DXGI_FORMAT_R16_UINT;
    case Format::rg16_uint: return DXGI_FORMAT_R16G16_UINT;
    case Format::rgba16_uint: return DXGI_FORMAT_R16G16B16A16_UINT;
    case Format::r32_uint: return DXGI_FORMAT_R32_UINT;
    case Format::rg32_uint: return DXGI_FORMAT_R32G32_UINT;
    case Format::rgba32_uint: return DXGI_FORMAT_R32G32B32A32_UINT;
    case Format::r16_float: return DXGI_FORMAT_R16_FLOAT;
    case Format::rg16_float: return DXGI_FORMAT_R16G16_FLOAT;
    case Format::rgba16_float: return DXGI_FORMAT_R16G16B16A16_FLOAT;
    case Format::r32_float: return DXGI_FORMAT_R32_FLOAT;
    case Format::rg32_float: return DXGI_FORMAT_R32G32_FLOAT;
    case Format::rgba32_float: return DXGI_FORMAT_R32G32B32A32_FLOAT;
    case Format::rgb10a2_unorm: return DXGI_FORMAT_R10G10B10A2_UNORM;
    case Format::rg11b10_float: return DXGI_FORMAT_R11G11B10_FLOAT;
    case Format::d16_unorm: return DXGI_FORMAT_D16_UNORM;
    case Format::d24_unorm: // Leaves the stencil plane unused.
    case Format::d24_unorm_s8_uint: return DXGI_FORMAT_D24_UNORM_S8_UINT;
    case Format::d32_float: return DXGI_FORMAT_D32_FLOAT;
    case Format::d32_float_s8_uint: return DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
    case Format::bc3_srgb: return DXGI_FORMAT_BC3_UNORM_SRGB;
    case Format::bc3_unorm: return DXGI_FORMAT_BC3_UNORM;
    case Format::bc5_rg: return DXGI_FORMAT_BC5_UNORM;
    case Format::bc6h_ufloat: return DXGI_FORMAT_BC6H_UF16;
    case Format::bc6h_sfloat: return DXGI_FORMAT_BC6H_SF16;
    case Format::bc7_srgb: return DXGI_FORMAT_BC7_UNORM_SRGB;
    case Format::bc7_unorm: return DXGI_FORMAT_BC7_UNORM;
    // No DXGI format. B5G5R5A1 keeps alpha in the high bit, r5g5b5a1 in the low one.
    case Format::r8_srgb:
    case Format::rg8_srgb:
    case Format::r5g5b5a1_unorm:
    case Format::bgra8_uint:
    case Format::s8_uint:
    case Format::eac_rg:
    case Format::astc_4x4_srgb:
    case Format::astc_4x4_unorm:
    case Format::undefined: return DXGI_FORMAT_UNKNOWN;
    }
    return DXGI_FORMAT_UNKNOWN;
}

// The format of a shader view. Only depth and stencil planes differ from to_dxgi().
constexpr DXGI_FORMAT to_shader_format(Format format, bool stencil) noexcept
{
    switch (format)
    {
    case Format::d16_unorm: return DXGI_FORMAT_R16_UNORM;
    case Format::d24_unorm:
    case Format::d24_unorm_s8_uint: return stencil ? DXGI_FORMAT_X24_TYPELESS_G8_UINT : DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
    case Format::d32_float: return DXGI_FORMAT_R32_FLOAT;
    case Format::d32_float_s8_uint: return stencil ? DXGI_FORMAT_X32_TYPELESS_G8X24_UINT : DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
    default: return to_dxgi(format);
    }
}

constexpr uint32 plane_count(Format format) noexcept
{
    return format == Format::d24_unorm || format == Format::d24_unorm_s8_uint || format == Format::d32_float_s8_uint ? 2 : 1;
}

constexpr uint32 mip_extent(uint32 extent, uint32 mip_level) noexcept
{
    return extent >> mip_level ? extent >> mip_level : 1;
}

D3D12_BLEND to_d3d12(BlendFactor factor, bool alpha) noexcept
{
    // D3D12 rejects color factors for alpha, where they mean the alpha component.
    switch (factor)
    {
    case BlendFactor::zero: return D3D12_BLEND_ZERO;
    case BlendFactor::one: return D3D12_BLEND_ONE;
    case BlendFactor::source_color: return alpha ? D3D12_BLEND_SRC_ALPHA : D3D12_BLEND_SRC_COLOR;
    case BlendFactor::one_minus_source_color: return alpha ? D3D12_BLEND_INV_SRC_ALPHA : D3D12_BLEND_INV_SRC_COLOR;
    case BlendFactor::destination_color: return alpha ? D3D12_BLEND_DEST_ALPHA : D3D12_BLEND_DEST_COLOR;
    case BlendFactor::one_minus_destination_color: return alpha ? D3D12_BLEND_INV_DEST_ALPHA : D3D12_BLEND_INV_DEST_COLOR;
    case BlendFactor::source_alpha: return D3D12_BLEND_SRC_ALPHA;
    case BlendFactor::one_minus_source_alpha: return D3D12_BLEND_INV_SRC_ALPHA;
    case BlendFactor::destination_alpha: return D3D12_BLEND_DEST_ALPHA;
    case BlendFactor::one_minus_destination_alpha: return D3D12_BLEND_INV_DEST_ALPHA;
    case BlendFactor::source_alpha_saturate: return alpha ? D3D12_BLEND_ONE : D3D12_BLEND_SRC_ALPHA_SAT;
    }
    return D3D12_BLEND_ZERO;
}

// Records the pending dependency as one global barrier, which covers all buffers and textures. The rule for each side:
// - Stages map to four scopes: indirect arguments, draws, compute and copies. Any raster stage means whole draws.
// - Before also covers logically earlier stages: indirect arguments precede draws and compute. After also covers later ones.
//   D3D12 rejects a scope without an access of its own, so these bring a read, which needs no flush before.
// - Depth accesses need a texture barrier, which render passes record, and a scope may have no access, as in an execution dependency.
//   Either makes both sides use the common access, which includes all others.
// - Host stages need nothing. Fences make GPU writes visible to the CPU, and submission does the reverse.
void flush_barriers(CommandBuffer* commands) noexcept
{
    const Stage stages[]{commands->before, commands->after};
    const Access accesses[]{commands->before_access, commands->after_access};
    commands->before = commands->after = Stage::none;
    commands->before_access = commands->after_access = Access::none;
    constexpr D3D12_BARRIER_ACCESS shader_access = D3D12_BARRIER_ACCESS_SHADER_RESOURCE | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
    constexpr D3D12_BARRIER_ACCESS draw_access = shader_access | D3D12_BARRIER_ACCESS_RENDER_TARGET | D3D12_BARRIER_ACCESS_INDEX_BUFFER;
    constexpr D3D12_BARRIER_ACCESS copy_access = D3D12_BARRIER_ACCESS_COPY_SOURCE | D3D12_BARRIER_ACCESS_COPY_DEST;
    D3D12_BARRIER_SYNC sync[2]{};
    D3D12_BARRIER_ACCESS access[2]{};
    bool common = false;
    for (uint32 side = 0; side < 2; ++side)
    {
        // Shaders also read through UAVs.
        if (has_flag(accesses[side], Access::shader_read)) access[side] |= shader_access;
        if (has_flag(accesses[side], Access::shader_write)) access[side] |= D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
        if (has_flag(accesses[side], Access::color_read | Access::color_write)) access[side] |= D3D12_BARRIER_ACCESS_RENDER_TARGET;
        if (has_flag(accesses[side], Access::index_read)) access[side] |= D3D12_BARRIER_ACCESS_INDEX_BUFFER;
        if (has_flag(accesses[side], Access::indirect_read)) access[side] |= D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT;
        if (has_flag(accesses[side], Access::transfer_read)) access[side] |= D3D12_BARRIER_ACCESS_COPY_SOURCE;
        if (has_flag(accesses[side], Access::transfer_write)) access[side] |= D3D12_BARRIER_ACCESS_COPY_DEST;
        if (has_flag(accesses[side], Access::depth_stencil_read | Access::depth_stencil_write)) common = true;
        if (has_flag(stages[side], Stage::all_commands))
        {
            sync[side] = D3D12_BARRIER_SYNC_ALL;
            if (access[side] == D3D12_BARRIER_ACCESS_COMMON) common = true;
            continue;
        }

        bool indirect = has_flag(stages[side], Stage::indirect | Stage::dispatch_indirect);
        bool draws = has_flag(stages[side], Stage::index_input | Stage::vertex | Stage::task | Stage::mesh | Stage::depth_stencil_tests | Stage::fragment |
                                            Stage::color_output);
        bool compute = has_flag(stages[side], Stage::compute);
        if (side == 0 && (draws || compute))
        {
            indirect = true;
            access[side] |= D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT;
        }
        if (side == 1 && indirect)
        {
            draws |= has_flag(stages[side], Stage::indirect);
            compute = true;
            access[side] |= D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
        }
        const struct
        {
            bool used;
            D3D12_BARRIER_SYNC sync;
            D3D12_BARRIER_ACCESS access;
        } scopes[]{
            {indirect, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT},
            {draws, D3D12_BARRIER_SYNC_DRAW, draw_access},
            {compute, D3D12_BARRIER_SYNC_COMPUTE_SHADING, shader_access},
            {has_flag(stages[side], Stage::transfer), D3D12_BARRIER_SYNC_COPY, copy_access},
        };
        for (const auto& scope : scopes)
        {
            if (!scope.used) continue;
            sync[side] |= scope.sync;
            if (!has_flag(access[side], scope.access)) common = true;
        }
    }
    if (sync[0] == D3D12_BARRIER_SYNC_NONE || sync[1] == D3D12_BARRIER_SYNC_NONE) return;
    const D3D12_GLOBAL_BARRIER global{
        .SyncBefore = sync[0],
        .SyncAfter = sync[1],
        .AccessBefore = common ? D3D12_BARRIER_ACCESS_COMMON : access[0],
        .AccessAfter = common ? D3D12_BARRIER_ACCESS_COMMON : access[1],
    };
    const D3D12_BARRIER_GROUP group{.Type = D3D12_BARRIER_TYPE_GLOBAL, .NumBarriers = 1, .pGlobalBarriers = &global};
    commands->list->Barrier(1, &group);
}

D3D12_TEXTURE_BARRIER attachment_barrier(const RenderView& view, D3D12_BARRIER_SYNC sync_before, D3D12_BARRIER_SYNC sync_after,
                                         D3D12_BARRIER_ACCESS access_before, D3D12_BARRIER_ACCESS access_after,
                                         D3D12_BARRIER_LAYOUT layout_before, D3D12_BARRIER_LAYOUT layout_after) noexcept
{
    return {
        .SyncBefore = sync_before,
        .SyncAfter = sync_after,
        .AccessBefore = access_before,
        .AccessAfter = access_after,
        .LayoutBefore = layout_before,
        .LayoutAfter = layout_after,
        .pResource = view.texture->resource,
        .Subresources = {
            .IndexOrFirstMipLevel = view.mip_level,
            .NumMipLevels = 1,
            .FirstArraySlice = view.slice,
            .NumArraySlices = 1,
            .FirstPlane = 0,
            .NumPlanes = plane_count(view.texture->format),
        },
    };
}

void record_texture_barriers(CommandBuffer* commands, const D3D12_TEXTURE_BARRIER* barriers, uint32 count) noexcept
{
    if (!count) return;
    const D3D12_BARRIER_GROUP group{.Type = D3D12_BARRIER_TYPE_TEXTURE, .NumBarriers = count, .pTextureBarriers = barriers};
    commands->list->Barrier(1, &group);
}

uint32 subresource(const RenderView& view, uint32 plane = 0) noexcept
{
    return view.mip_level + (view.slice + plane * view.texture->layer_count) * view.texture->mip_levels;
}

D3D12_CPU_DESCRIPTOR_HANDLE cpu_descriptor(ID3D12DescriptorHeap* heap, uint32 index, uint32 stride) noexcept
{
    return {.ptr = heap->GetCPUDescriptorHandleForHeapStart().ptr + SIZE_T(index) * stride};
}

[[nodiscard]] Error create_descriptor_heap(Device* device, D3D12_DESCRIPTOR_HEAP_TYPE type, uint32 count, bool shader_visible,
                                           ID3D12DescriptorHeap** heap) noexcept
{
    const D3D12_DESCRIPTOR_HEAP_DESC desc{
        .Type = type,
        .NumDescriptors = count,
        .Flags = shader_visible ? D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE : D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
    };
    return error_from_hr(device, device->device->CreateDescriptorHeap(&desc, IID_PPV_ARGS(heap)), "CreateDescriptorHeap");
}

constexpr uint64 align_up(uint64 value, uint64 alignment) noexcept
{
    return (value + alignment - 1) / alignment * alignment;
}

constexpr D3D12_RESOURCE_DESC1 buffer_desc(uint64 size) noexcept
{
    return {
        .Dimension = D3D12_RESOURCE_DIMENSION_BUFFER,
        .Width = size,
        .Height = 1,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .SampleDesc = {.Count = 1},
        .Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        .Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
}

// A buffer with memory of its own, for query results.
[[nodiscard]] Error create_readback_buffer(Device* device, uint64 size, ID3D12Resource** buffer) noexcept
{
    const D3D12_RESOURCE_DESC1 desc = buffer_desc(size);
    return error_from_hr(device, device->device->CreateCommittedResource3(&device->heap_properties[static_cast<uint32>(MemoryType::readback)],
        D3D12_HEAP_FLAG_CREATE_NOT_ZEROED, &desc, D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, nullptr, 0, nullptr, IID_PPV_ARGS(buffer)),
        "CreateCommittedResource3", size);
}

[[nodiscard]] Error create_placed_buffer(Device* device, ID3D12Heap* memory, uint64 offset, uint64 size, ID3D12Resource** buffer) noexcept
{
    const D3D12_RESOURCE_DESC1 desc = buffer_desc(size);
    return error_from_hr(device, device->device->CreatePlacedResource2(memory, offset, &desc, D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, 0, nullptr,
                                                                       IID_PPV_ARGS(buffer)), "CreatePlacedResource2 (GPU heap)", size);
}

// Views of a window without a heap are null: reads return zero and writes are dropped. Call with heap_lock held.
void write_window_descriptors(Device* device, uint32 number, uint64 size) noexcept
{
    const Window& window = device->windows[number];
    const uint32 count = static_cast<uint32>((size < device->view_size ? size : device->view_size) / 4);
    const D3D12_SHADER_RESOURCE_VIEW_DESC srv{
        .Format = DXGI_FORMAT_R32_TYPELESS,
        .ViewDimension = D3D12_SRV_DIMENSION_BUFFER,
        .Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        .Buffer = {.NumElements = count, .Flags = D3D12_BUFFER_SRV_FLAG_RAW},
    };
    const D3D12_UNORDERED_ACCESS_VIEW_DESC uav{
        .Format = DXGI_FORMAT_R32_TYPELESS,
        .ViewDimension = D3D12_UAV_DIMENSION_BUFFER,
        .Buffer = {.FirstElement = window.offset / 4, .NumElements = count, .Flags = D3D12_BUFFER_UAV_FLAG_RAW},
    };
    const D3D12_CPU_DESCRIPTOR_HANDLE source = cpu_descriptor(device->buffer_descriptors, 2 * number, device->resource_stride);
    device->device->CreateShaderResourceView(window.srv_buffer, &srv, source);
    device->device->CreateUnorderedAccessView(window.buffer, nullptr, &uav,
        cpu_descriptor(device->buffer_descriptors, 2 * number + 1, device->resource_stride));
    for (TextureDescriptorHeap* heap = device->texture_heaps; heap; heap = heap->next)
        device->device->CopyDescriptorsSimple(2, cpu_descriptor(heap->gpu, 2 * number, device->resource_stride), source,
                                              D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
}

DeviceInit fail_device_creation(Device* device, Error error, const char* message = nullptr) noexcept
{
    if (error_callback && message) error_callback(message, false);
    destroy_device(device);
    return {.error = error};
}

void wait_queue(Device* device) noexcept
{
    require_hr(device, device->queue->Signal(device->idle_fence, ++device->idle_value), "ID3D12CommandQueue::Signal");
    require_hr(device, device->idle_fence->SetEventOnCompletion(device->idle_value, nullptr), "ID3D12Fence::SetEventOnCompletion");
    require_hr(device, device->device->GetDeviceRemovedReason(), "Waiting for the device");
}

uint32x2 window_extent(const Swapchain& swapchain) noexcept
{
    RECT rect{};
    if (!GetClientRect(swapchain.window, &rect)) return {};
    return {.x = static_cast<uint32>(rect.right), .y = static_cast<uint32>(rect.bottom)};
}

bool wait_for_release(Swapchain& swapchain, uint32 timeout_ms) noexcept
{
    for (; swapchain.releases; --swapchain.releases)
        if (WaitForSingleObject(swapchain.frame_latency, timeout_ms) == WAIT_TIMEOUT)
        {
            // A hidden window may not complete its presents. Never require more than one later.
            swapchain.releases = 1;
            return false;
        }
    return true;
}

void release_swapchain_images(Swapchain& swapchain) noexcept
{
    for (Texture& image : swapchain.images)
    {
        release(image.resource);
        image.resource = nullptr;
    }
}

Error recreate_swapchain(Device* device) noexcept
{
    Swapchain& swapchain = *device->swapchain;
    assert(!swapchain.acquired);
    // A flip-model swapchain has no late-tearing mode.
    if (swapchain.present_mode == PresentMode::adaptive || (swapchain.present_mode == PresentMode::immediate && !swapchain.tearing)) return Error::unsupported;
    // Flip-model images are not sRGB. Their render target views are.
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    switch (swapchain.format)
    {
    case Format::rgba8_srgb:
    case Format::rgba8_unorm: format = DXGI_FORMAT_R8G8B8A8_UNORM; break;
    case Format::bgra8_srgb:
    case Format::bgra8_unorm: format = DXGI_FORMAT_B8G8R8A8_UNORM; break;
    case Format::rgb10a2_unorm: format = DXGI_FORMAT_R10G10B10A2_UNORM; break;
    case Format::rgba16_float: format = DXGI_FORMAT_R16G16B16A16_FLOAT; break;
    default: return Error::unsupported;
    }
    if ((swapchain.color_space == ColorSpace::extended_srgb_linear) != (swapchain.format == Format::rgba16_float)) return Error::unsupported;

    const uint32x2 extent = window_extent(swapchain);
    swapchain.width = 0;
    swapchain.height = 0;
    if (!extent.x || !extent.y) return Error::none;

    const uint32 flags = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT | (swapchain.tearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0);
    if (swapchain.handle)
    {
        wait_queue(device);
        release_swapchain_images(swapchain);
        const Error error = error_from_hr(device, swapchain.handle->ResizeBuffers(swapchain.image_count, extent.x, extent.y, format, flags), "ResizeBuffers");
        if (error != Error::none) return error;
    }
    else
    {
        const DXGI_SWAP_CHAIN_DESC1 desc{
            .Width = extent.x,
            .Height = extent.y,
            .Format = format,
            .SampleDesc = {.Count = 1},
            .BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT,
            .BufferCount = swapchain.image_count,
            .Scaling = DXGI_SCALING_NONE,
            .SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD,
            .AlphaMode = DXGI_ALPHA_MODE_IGNORE,
            .Flags = flags,
        };
        IDXGISwapChain1* created = nullptr;
        Error error = error_from_hr(device, device->factory->CreateSwapChainForHwnd(device->queue, swapchain.window, &desc, nullptr, nullptr, &created),
                                    "CreateSwapChainForHwnd");
        if (error != Error::none) return error;
        const HRESULT result = created->QueryInterface(IID_PPV_ARGS(&swapchain.handle));
        created->Release();
        error = error_from_hr(device, result, "IDXGISwapChain4");
        if (error != Error::none) return error;
        device->factory->MakeWindowAssociation(swapchain.window, DXGI_MWA_NO_ALT_ENTER);
        swapchain.max_latency = swapchain.image_count;
        error = error_from_hr(device, swapchain.handle->SetMaximumFrameLatency(swapchain.max_latency), "SetMaximumFrameLatency");
        if (error != Error::none) return error;
        swapchain.frame_latency = swapchain.handle->GetFrameLatencyWaitableObject();
    }
    const DXGI_COLOR_SPACE_TYPE color_space = swapchain.color_space == ColorSpace::extended_srgb_linear
        ? DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709 : DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
    uint32 color_support = 0;
    if (FAILED(swapchain.handle->CheckColorSpaceSupport(color_space, &color_support)) || !(color_support & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT))
        return Error::unsupported;
    Error error = error_from_hr(device, swapchain.handle->SetColorSpace1(color_space), "SetColorSpace1");
    for (uint32 index = 0; index < swapchain.image_count && error == Error::none; ++index)
    {
        Texture& image = swapchain.images[index];
        image = {
            .state = device,
            .extent = {.x = extent.x, .y = extent.y, .z = 1},
            .format = swapchain.format,
            .layout = D3D12_BARRIER_LAYOUT_PRESENT, // Also allows sampling and copies, so presentation needs no transition.
        };
        error = error_from_hr(device, swapchain.handle->GetBuffer(index, IID_PPV_ARGS(&image.resource)), "IDXGISwapChain::GetBuffer");
        swapchain.render_views[index] = {.texture = &image, .format = to_dxgi(swapchain.format), .width = extent.x, .height = extent.y};
    }
    if (error != Error::none) return error;
    swapchain.width = extent.x;
    swapchain.height = extent.y;
    return Error::none;
}

} // namespace

void set_error_callback(ErrorCallback callback) noexcept
{
    error_callback = callback;
}

DeviceInit create_device(const DeviceDesc& desc) noexcept
{
    assert(desc.desired_queue_count != 0 && "create_device requires at least one queue");
    assert(desc.desired_swapchain_image_count != 0 && desc.desired_swapchain_image_count <= max_swapchain_images);
    if (desc.desired_compute_queue_count || desc.desired_copy_queue_count)
    {
        if (error_callback) error_callback("The D3D12 backend has one general queue and no compute-only or copy-only queues.", false);
        return {.error = Error::unsupported};
    }

    // 1 enables the debug layer, 2 also GPU-based validation. Enable it before creating a device.
    char debug[8]{};
    GetEnvironmentVariableA("NGA_D3D12_DEBUG", debug, sizeof(debug));
    const bool debug_layer = debug[0] == '1' || debug[0] == '2';
    if (debug_layer)
    {
        ID3D12Debug1* layer = nullptr;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&layer))))
        {
            layer->EnableDebugLayer();
            layer->SetEnableGPUBasedValidation(debug[0] == '2');
            layer->Release();
        }
        else if (error_callback) error_callback("The D3D12 debug layer is unavailable. Install the Windows Graphics Tools feature.", false);
    }

    Device* device = new Device;
    device->timestamp_query_count = desc.timestamp_query_count;
    Error error = error_from_hr(device, CreateDXGIFactory2(0, IID_PPV_ARGS(&device->factory)), "CreateDXGIFactory2");
    if (error != Error::none) return fail_device_creation(device, error);

    // An explicit choice must fail rather than fall back to another compatible GPU. Otherwise take the fastest compatible one.
    const bool choose = desc.device_index != ~0u || desc.device_name.size;
    bool found = false;
    char message[2048] = "No compatible GPU found.";
    D3D12_FEATURE_DATA_D3D12_OPTIONS4 options4{};
    D3D12_FEATURE_DATA_D3D12_OPTIONS13 options13{};
    for (uint32 index = 0; !device->device; ++index)
    {
        IDXGIAdapter1* adapter = nullptr;
        if (FAILED(choose ? device->factory->EnumAdapters1(index, &adapter)
                          : device->factory->EnumAdapterByGpuPreference(index, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter)))) break;
        DXGI_ADAPTER_DESC1 adapter_desc{};
        adapter->GetDesc1(&adapter_desc);
        WideCharToMultiByte(CP_UTF8, 0, adapter_desc.Description, -1, device->name, sizeof(device->name) - 1, nullptr, nullptr);
        bool match = desc.device_index == ~0u ? !choose : index == desc.device_index;
        const size_t length = strlen(device->name);
        for (size_t first = 0; choose && desc.device_index == ~0u && !match && first + desc.device_name.size <= length; ++first)
            match = !memcmp(device->name + first, desc.device_name.data, desc.device_name.size);
        if (!match)
        {
            adapter->Release();
            continue;
        }
        found = true;
        // Views and heaps of about 4 GiB break: a raw UAV of 4 GiB reads zeros, a raw SRV less than 32 bytes shorter removes the device, and so do
        // heaps of 4 GiB in system memory or 64 KiB less in video memory. WARP fails when a shader writes through a UAV of 2 GiB.
        device->view_size = (uint64{adapter_desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE ? 2u : 4u} << 30) - (1 << 20);
        ID3D12Device12* candidate = nullptr;
        const HRESULT result = D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&candidate));
        adapter->Release();
        D3D12_FEATURE_DATA_SHADER_MODEL shader_model{.HighestShaderModel = D3D_SHADER_MODEL_6_6};
        D3D12_FEATURE_DATA_D3D12_OPTIONS options{};
        D3D12_FEATURE_DATA_D3D12_OPTIONS12 options12{};
        D3D12_FEATURE_DATA_D3D12_OPTIONS14 options14{};
        if (candidate)
        {
            if (FAILED(candidate->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &shader_model, sizeof(shader_model)))) shader_model = {};
            candidate->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &options, sizeof(options));
            candidate->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &options4, sizeof(options4));
            candidate->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS12, &options12, sizeof(options12));
            candidate->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS13, &options13, sizeof(options13));
            candidate->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS14, &options14, sizeof(options14));
        }
        const struct
        {
            bool available;
            const char* name;
        } requirements[]{
            {result != E_NOINTERFACE, "ID3D12Device12"},
            {candidate || result == E_NOINTERFACE, "feature level 12_0"},
            {!candidate || shader_model.HighestShaderModel >= D3D_SHADER_MODEL_6_6, "Shader Model 6.6"},
            {!candidate || options.ResourceBindingTier >= D3D12_RESOURCE_BINDING_TIER_3, "resource binding tier 3"},
            {!candidate || options.ResourceHeapTier >= D3D12_RESOURCE_HEAP_TIER_2, "resource heap tier 2"},
            {!candidate || options12.EnhancedBarriersSupported, "enhanced barriers"},
            {!candidate || options12.RelaxedFormatCastingSupported, "relaxed format casting"},
            {!candidate || options13.UnrestrictedBufferTextureCopyPitchSupported, "unrestricted texture copy pitch"},
            {!candidate || options13.InvertedViewportHeightFlipsYSupported, "inverted viewport height"},
            {!candidate || options14.IndependentFrontAndBackStencilRefMaskSupported, "independent front and back stencil references"},
        };
        bool compatible = true;
        for (const auto& requirement : requirements)
        {
            if (requirement.available) continue;
            const size_t used = strlen(message);
            snprintf(message + used, sizeof(message) - used, "%s%s", compatible ? "\n" : ", ", compatible ? device->name : requirement.name);
            if (compatible) snprintf(message + strlen(message), sizeof(message) - strlen(message), " lacks %s", requirement.name);
            compatible = false;
        }
        if (compatible) device->device = candidate;
        else release(candidate);
        if (choose) break;
    }
    if (!device->device) return fail_device_creation(device, Error::unsupported, choose && !found ? "Requested D3D12 GPU not found." : message);

    if (debug_layer && SUCCEEDED(device->device->QueryInterface(IID_PPV_ARGS(&device->info_queue))))
    {
        D3D12_MESSAGE_SEVERITY severities[]{D3D12_MESSAGE_SEVERITY_INFO, D3D12_MESSAGE_SEVERITY_MESSAGE};
        // Performance advice the API leaves no room for: textures have no clear value, and a submission may only initialize textures.
        D3D12_MESSAGE_ID ids[]{D3D12_MESSAGE_ID_CLEARRENDERTARGETVIEW_MISMATCHINGCLEARVALUE, D3D12_MESSAGE_ID_CLEARDEPTHSTENCILVIEW_MISMATCHINGCLEARVALUE,
                               D3D12_MESSAGE_ID_NON_OPTIMAL_BARRIER_ONLY_EXECUTE_COMMAND_LISTS,
                               // Index buffers in memory with two buffers. Only the SRV buffers of heaps over 4 GiB overlap others, on purpose. The
                               // message says that this may be fine. Global barriers cover both, as they name no resource.
                               D3D12_MESSAGE_ID_HEAP_ADDRESS_RANGE_INTERSECTS_MULTIPLE_BUFFERS};
        D3D12_INFO_QUEUE_FILTER filter{.DenyList = {.NumSeverities = 2, .pSeverityList = severities, .NumIDs = 4, .pIDList = ids}};
        device->info_queue->AddStorageFilterEntries(&filter);
        device->info_queue->ClearStoredMessages(); // A notice that GPU-based validation is slow.
    }

    const D3D12_COMMAND_QUEUE_DESC queue_desc{.Type = D3D12_COMMAND_LIST_TYPE_DIRECT};
    error = error_from_hr(device, device->device->CreateCommandQueue(&queue_desc, IID_PPV_ARGS(&device->queue)), "CreateCommandQueue");
    if (error != Error::none) return fail_device_creation(device, error);
    error = error_from_hr(device, device->device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&device->idle_fence)), "CreateFence");
    if (error != Error::none) return fail_device_creation(device, error);

    D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT address_support{};
    device->device->CheckFeatureSupport(D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT, &address_support, sizeof(address_support));
    D3D12_FEATURE_DATA_ARCHITECTURE1 architecture{};
    device->device->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE1, &architecture, sizeof(architecture));
    // Devices whose buffers can exceed 4 GiB have larger heaps in video memory. In system memory these can remove the device, and with unified
    // memory there is no other.
    device->max_heap_size = device->view_size;
    if (address_support.MaxGPUVirtualAddressBitsPerResource > 32 && !architecture.UMA)
    {
        const uint64 buffer_size = uint64{1} << address_support.MaxGPUVirtualAddressBitsPerResource;
        device->max_heap_size = buffer_size < (max_windows - 1) * window_size ? buffer_size : (max_windows - 1) * window_size;
    }

    // Upload and readback heaps cannot have a UAV. The equivalent custom heaps can.
    device->heap_properties[static_cast<uint32>(MemoryType::cpu_visible)] = device->device->GetCustomHeapProperties(0, D3D12_HEAP_TYPE_UPLOAD);
    device->heap_properties[static_cast<uint32>(MemoryType::staging)] = device->heap_properties[static_cast<uint32>(MemoryType::cpu_visible)];
    device->heap_properties[static_cast<uint32>(MemoryType::gpu_only)] = {.Type = D3D12_HEAP_TYPE_DEFAULT};
    device->heap_properties[static_cast<uint32>(MemoryType::readback)] = device->device->GetCustomHeapProperties(0, D3D12_HEAP_TYPE_READBACK);
    D3D12_FEATURE_DATA_D3D12_OPTIONS16 options16{};
    device->device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS16, &options16, sizeof(options16));
    device->heap_properties[static_cast<uint32>(MemoryType::gpu_upload)] = options16.GPUUploadHeapSupported
        ? D3D12_HEAP_PROPERTIES{.Type = D3D12_HEAP_TYPE_GPU_UPLOAD} : device->heap_properties[static_cast<uint32>(MemoryType::cpu_visible)];

    const D3D12_ROOT_PARAMETER1 root_address{
        .ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        .Constants = {.ShaderRegister = 0, .RegisterSpace = 0, .Num32BitValues = 2},
        .ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL,
    };
    const D3D12_VERSIONED_ROOT_SIGNATURE_DESC root_desc{
        .Version = D3D_ROOT_SIGNATURE_VERSION_1_1,
        .Desc_1_1 = {
            .NumParameters = 1,
            .pParameters = &root_address,
            .Flags = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
        },
    };
    ID3DBlob* root_blob = nullptr;
    error = error_from_hr(device, D3D12SerializeVersionedRootSignature(&root_desc, &root_blob, nullptr), "D3D12SerializeVersionedRootSignature");
    if (error != Error::none) return fail_device_creation(device, error);
    const HRESULT root_result = device->device->CreateRootSignature(0, root_blob->GetBufferPointer(), root_blob->GetBufferSize(),
                                                                     IID_PPV_ARGS(&device->root_signature));
    root_blob->Release();
    error = error_from_hr(device, root_result, "CreateRootSignature");
    if (error != Error::none) return fail_device_creation(device, error);

    const struct
    {
        D3D12_INDIRECT_ARGUMENT_TYPE type;
        uint32 stride;
        ID3D12CommandSignature** signature;
    } signatures[]{
        {D3D12_INDIRECT_ARGUMENT_TYPE_DRAW, sizeof(D3D12_DRAW_ARGUMENTS), &device->draw_signature},
        {D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED, sizeof(D3D12_DRAW_INDEXED_ARGUMENTS), &device->draw_indexed_signature},
        {D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, sizeof(D3D12_DISPATCH_ARGUMENTS), &device->dispatch_signature},
    };
    for (const auto& signature : signatures)
    {
        const D3D12_INDIRECT_ARGUMENT_DESC argument{.Type = signature.type};
        const D3D12_COMMAND_SIGNATURE_DESC signature_desc{.ByteStride = signature.stride, .NumArgumentDescs = 1, .pArgumentDescs = &argument};
        error = error_from_hr(device, device->device->CreateCommandSignature(&signature_desc, nullptr, IID_PPV_ARGS(signature.signature)),
            "CreateCommandSignature");
        if (error != Error::none) return fail_device_creation(device, error);
    }

    device->resource_stride = device->device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    device->sampler_stride = device->device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
    device->render_target_stride = device->device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    error = create_descriptor_heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, buffer_descriptor_count, false, &device->buffer_descriptors);
    if (error != Error::none) return fail_device_creation(device, error);
    for (uint32 number = 0; number < max_windows; ++number) write_window_descriptors(device, number, 0);
    device->default_textures = create_texture_descriptor_heap(device, 1);
    device->default_samplers = create_sampler_descriptor_heap(device, 1);
    if (!device->default_textures || !device->default_samplers) return fail_device_creation(device, Error::driver_error);

    for (uint32 value = 0; value < format_count; ++value)
    {
        const Format format = static_cast<Format>(value);
        const TextureFormatInfo info = get_texture_format_info(format);
        D3D12_FEATURE_DATA_FORMAT_SUPPORT view{.Format = to_dxgi(format)};
        D3D12_FEATURE_DATA_FORMAT_SUPPORT shader{.Format = to_shader_format(format, false)};
        if (view.Format == DXGI_FORMAT_UNKNOWN ||
            FAILED(device->device->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &view, sizeof(view))) ||
            FAILED(device->device->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &shader, sizeof(shader))) ||
            !has_flag(view.Support1, D3D12_FORMAT_SUPPORT1_TEXTURE2D)) continue;
        TextureUsage usages = TextureUsage::none;
        // Copies select no aspect, so combined depth and stencil formats have none.
        if (!info.depth || !info.stencil) usages = usages | TextureUsage::transfer_source | TextureUsage::transfer_destination;
        if (has_flag(shader.Support1, D3D12_FORMAT_SUPPORT1_SHADER_LOAD | D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE)) usages = usages | TextureUsage::sampled;
        if (!info.depth && has_flag(shader.Support2, D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD) && has_flag(shader.Support2, D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE))
            usages = usages | TextureUsage::storage;
        if (has_flag(view.Support1, D3D12_FORMAT_SUPPORT1_RENDER_TARGET)) usages = usages | TextureUsage::color_attachment;
        if (has_flag(view.Support1, D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL)) usages = usages | TextureUsage::depth_stencil_attachment;
        device->format_usages[value] = static_cast<uint32>(usages);
    }

    uint64 timestamp_frequency = 0;
    error = error_from_hr(device, device->queue->GetTimestampFrequency(&timestamp_frequency), "GetTimestampFrequency");
    if (error != Error::none) return fail_device_creation(device, error);
    device->inverted_depth_range = options13.InvertedViewportDepthFlipsZSupported;
    device->multisample_alignment = options4.MSAA64KBAlignedTextureSupported ? D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT
                                                                              : D3D12_DEFAULT_MSAA_RESOURCE_PLACEMENT_ALIGNMENT;
    device->caps = {
        .device_name = device->name,
        .queue_count = 1,
        .general_queue_count = 1,
        .max_push_data_size = sizeof(uint64),
        .root_alignment = 16,
        .texture_heap_alignment = device->multisample_alignment,
        .sampled_depth = Format::d32_float, // D3D12 has 24-bit depth only together with a stencil plane.
        .timestamp_period_ns = float(1e9 / double(timestamp_frequency)),
        .sub_texel_precision_bits = D3D12_SUBTEXEL_FRACTIONAL_BIT_COUNT,
        .texture_compression_bc = true,
        .storage_input_output16 = bool(options4.Native16BitShaderOpsSupported),
        .storage_root16 = bool(options4.Native16BitShaderOpsSupported),
        .fragment_queries = true,
        .gpu_upload = bool(options16.GPUUploadHeapSupported),
        .backend = Backend::d3d12,
    };

    if (desc.window)
    {
        BOOL tearing = FALSE;
        device->factory->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tearing, sizeof(tearing));
        device->swapchain = new Swapchain{
            .window = static_cast<HWND>(desc.window),
            // The flip model works with two images, but then a frame that misses a refresh blocks rendering until the next one: 60 Hz
            // drops to 30. A Radeon RX 6500 XT then also takes four times as long per frame, which keeps it there.
            .image_count = desc.desired_swapchain_image_count < 3 ? 3 : desc.desired_swapchain_image_count,
            .format = desc.swapchain_format,
            .color_space = desc.swapchain_color_space,
            .present_mode = desc.vsync ? PresentMode::fifo : PresentMode::immediate,
            .tearing = bool(tearing),
        };
        error = recreate_swapchain(device);
        if (error != Error::none)
            return fail_device_creation(device, error, error == Error::unsupported
                ? "The window does not support the requested swapchain format, color space or present mode." : nullptr);
    }
    return {.device = device};
}

void destroy_device(Device* device) noexcept
{
    if (!device) return;
    if (device->swapchain)
    {
        assert(!device->swapchain->acquired && "device destroyed while a swapchain image is acquired");
        if (device->queue && device->idle_fence) wait_queue(device);
        release_swapchain_images(*device->swapchain);
        release(device->swapchain->handle);
        if (device->swapchain->frame_latency) CloseHandle(device->swapchain->frame_latency);
        delete device->swapchain;
    }
    destroy_texture_descriptor_heap(device->default_textures);
    destroy_sampler_descriptor_heap(device->default_samplers);
    release(device->buffer_descriptors);
    release(device->dispatch_signature);
    release(device->draw_indexed_signature);
    release(device->draw_signature);
    release(device->root_signature);
    release(device->idle_fence);
    release(device->queue);
    release(device->factory);
    if (device->info_queue)
    {
        report_messages(device);
        device->info_queue->Release();
        // Children hold references. D3D12 returns one device per adapter, so another Device on it does as well.
        if (device->device->Release() && error_callback) error_callback("Resources or another device on this GPU outlive destroy_device.", false);
    }
    else release(device->device);
    delete device;
}

const DeviceCaps& get_device_caps(const Device* device) noexcept
{
    assert(device && "get_device_caps called with a null device");
    return device->caps;
}

bool supports_texture_format(const Device* device, Format format, TextureUsage usage) noexcept
{
    assert(device && static_cast<uint32>(format) < format_count && static_cast<uint32>(usage));
    return (static_cast<uint32>(usage) & ~device->format_usages[static_cast<uint32>(format)]) == 0;
}

uint32x2 get_drawable_extent(Device* device) noexcept
{
    assert(device && "get_drawable_extent called with a null device");
    return device->swapchain ? window_extent(*device->swapchain) : uint32x2{};
}

Error set_swapchain_format(Device* device, Format format, ColorSpace color_space) noexcept
{
    assert(device);
    if (!device->swapchain) return Error::unsupported;
    Swapchain& swapchain = *device->swapchain;
    const Format old_format = swapchain.format;
    const ColorSpace old_color_space = swapchain.color_space;
    if (format == old_format && color_space == old_color_space) return Error::none;
    swapchain.format = format;
    swapchain.color_space = color_space;
    const Error error = recreate_swapchain(device);
    if (error != Error::none)
    {
        swapchain.format = old_format;
        swapchain.color_space = old_color_space;
        // The failed attempt may have released the images. Acquire retries if this fails as well.
        if (recreate_swapchain(device) != Error::none) swapchain.width = 0;
    }
    return error;
}

Error set_swapchain_vsync(Device* device, bool enabled) noexcept
{
    return set_swapchain_present_mode(device, enabled ? PresentMode::fifo : PresentMode::immediate);
}

Error set_swapchain_present_mode(Device* device, PresentMode mode) noexcept
{
    assert(device);
    if (!device->swapchain) return Error::unsupported;
    assert(!device->swapchain->acquired);
    if (mode == PresentMode::adaptive || (mode == PresentMode::immediate && !device->swapchain->tearing)) return Error::unsupported;
    // The mode is an argument of Present; the images stay.
    device->swapchain->present_mode = mode;
    return Error::none;
}

Presentation get_presentation(Device* device) noexcept
{
    assert(device && device->swapchain);
    const Swapchain& swapchain = *device->swapchain;
    if (!swapchain.width || !swapchain.height) return {};
    return {.mode = swapchain.present_mode, .image_count = swapchain.image_count, .present_wait = true, .last_present_id = swapchain.last_present_id};
}

PresentWait wait_for_present(Device* device, uint32 limit, uint64 timeout_ns) noexcept
{
    assert(device && device->swapchain && !device->swapchain->acquired);
    Swapchain& swapchain = *device->swapchain;
    if (!limit || !swapchain.handle) return PresentWait::skipped;
    if (limit > DXGI_MAX_SWAP_CHAIN_BUFFERS) limit = DXGI_MAX_SWAP_CHAIN_BUFFERS;
    if (limit != swapchain.max_latency)
    {
        require_hr(device, swapchain.handle->SetMaximumFrameLatency(limit), "SetMaximumFrameLatency");
        // Raising the limit releases more frames, but lowering it takes none back.
        if (limit < swapchain.max_latency) swapchain.releases += swapchain.max_latency - limit;
        swapchain.max_latency = limit;
    }
    // Round up, or a short timeout would poll.
    const uint64 timeout_ms = timeout_ns / 1'000'000 + (timeout_ns % 1'000'000 != 0);
    return wait_for_release(swapchain, timeout_ms < INFINITE ? static_cast<uint32>(timeout_ms) : INFINITE) ? PresentWait::complete : PresentWait::timeout;
}

bool set_present_interval(Device*, uint64) noexcept
{
    return false;
}

TimelineSemaphore* create_timeline_semaphore(Device* device, uint64 initial_value) noexcept
{
    assert(device && "create_timeline_semaphore called with a null device");
    ID3D12Fence* fence = nullptr;
    if (error_from_hr(device, device->device->CreateFence(initial_value, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)),
        "CreateFence") != Error::none) return nullptr;
    return new TimelineSemaphore{.state = device, .fence = fence};
}

void destroy_timeline_semaphore(TimelineSemaphore* semaphore) noexcept
{
    if (!semaphore) return;
    semaphore->fence->Release();
    delete semaphore;
}

uint64 timeline_completed_value(const TimelineSemaphore* semaphore) noexcept
{
    assert(semaphore);
    const uint64 value = semaphore->fence->GetCompletedValue();
    // A lost device completes every fence with the largest value.
    if (value == ~uint64{0}) require_hr(semaphore->state, semaphore->state->device->GetDeviceRemovedReason(), "ID3D12Fence::GetCompletedValue");
    return value;
}

void wait_timeline(TimelinePoint point) noexcept
{
    assert(point.semaphore);
    const Device* device = point.semaphore->state;
    require_hr(device, point.semaphore->fence->SetEventOnCompletion(point.value, nullptr), "ID3D12Fence::SetEventOnCompletion");
    require_hr(device, device->device->GetDeviceRemovedReason(), "Waiting for a timeline semaphore");
}

void wait_idle(Device* device) noexcept
{
    assert(device && "wait_idle called with a null device");
    assert((!device->swapchain || !device->swapchain->acquired) && "wait_idle is not allowed while a swapchain image is acquired");
    wait_queue(device);
}

SwapchainFrame acquire(CommandBuffer* commands) noexcept
{
    assert(commands && commands->state->swapchain && !commands->state->swapchain->acquired);
    Device* device = commands->state;
    Swapchain& swapchain = *device->swapchain;
    const uint32x2 extent = window_extent(swapchain);
    if (!extent.x || !extent.y) return {};
    if (extent.x != swapchain.width || extent.y != swapchain.height)
    {
        if (recreate_swapchain(device) != Error::none) return {};
        if (!swapchain.width) return {};
    }
    if (!wait_for_release(swapchain, 100)) return {};
    swapchain.acquired = true;
    return {
        .render_view = &swapchain.render_views[swapchain.handle->GetCurrentBackBufferIndex()],
        .extent = {.x = swapchain.width, .y = swapchain.height},
    };
}

void submit_and_present(Device* device, const SubmitDesc& desc) noexcept
{
    assert(device && device->swapchain && device->swapchain->acquired);
    Swapchain& swapchain = *device->swapchain;
    swapchain.acquired = false;
    submit(device, desc);
    // Without vertical sync, only tearing replaces an image that is being displayed; the flip model otherwise drops the older queued one.
    const HRESULT result = swapchain.handle->Present(swapchain.present_mode == PresentMode::fifo ? 1 : 0,
                                                     swapchain.present_mode == PresentMode::immediate ? DXGI_PRESENT_ALLOW_TEARING : 0);
    require_hr(device, result, "IDXGISwapChain::Present");
    swapchain.releases = 1;
    ++swapchain.last_present_id;
}

GpuHeap create_gpu_heap(Device* device, uint64 byte_count, MemoryType memory) noexcept
{
    assert(device);
    // Windows has no CPU-visible heaps of 4 GiB.
    if (byte_count > (memory == MemoryType::gpu_only ? device->max_heap_size : device->view_size))
    {
        if (error_callback) error_callback("The GPU heap is too large for its memory type and this device.", false);
        return {};
    }
    // Raw views address whole words.
    const uint64 size = align_up(byte_count, 16);
    // At least the last MiB of the windows stays empty, so that an overrun does not reach the next heap.
    const uint64 windows_end = align_up(size + window_size - device->view_size, window_size);
    GpuHeapOwner* heap = new GpuHeapOwner{.state = device, .window_count = static_cast<uint32>(windows_end / window_size)};
    const D3D12_HEAP_DESC desc{
        .SizeInBytes = align_up(size, size > device->view_size ? 1 << 20 : D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT), // Skips sizes just below 4 GiB.
        .Properties = device->heap_properties[static_cast<uint32>(memory)],
        .Flags = D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | D3D12_HEAP_FLAG_CREATE_NOT_ZEROED,
    };
    Error error = error_from_hr(device, device->device->CreateHeap(&desc, IID_PPV_ARGS(&heap->memory)), "CreateHeap (GPU heap)", byte_count);
    if (error == Error::none) error = create_placed_buffer(device, heap->memory, 0, size, &heap->buffer);
    void* cpu = nullptr;
    if (error == Error::none && memory != MemoryType::gpu_only)
        error = error_from_hr(device, heap->buffer->Map(0, nullptr, &cpu), "ID3D12Resource::Map", byte_count);
    if (error == Error::none)
    {
        AcquireSRWLockExclusive(&device->heap_lock);
        uint32 end = 1, free = 0; // The first windows in a row that are free lie before the end.
        for (; free < heap->window_count && end < max_windows; ++end) free = device->windows[end].buffer ? 0 : free + 1;
        if (free == heap->window_count)
        {
            heap->window = end - free;
            for (uint32 index = 0; index < heap->window_count; ++index)
            {
                Window& window = device->windows[heap->window + index];
                window = {.buffer = heap->buffer, .offset = index * window_size, .srv_buffer = index ? nullptr : heap->buffer};
                window.address = heap->buffer->GetGPUVirtualAddress() + window.offset;
                if (window.offset >= size) continue; // Empty. Its views stay null.
                const uint64 rest = size - window.offset;
                if (index)
                {
                    const uint64 srv_size = rest < window_size ? rest : window_size;
                    const Error srv_error = create_placed_buffer(device, heap->memory, window.offset, srv_size, &window.srv_buffer);
                    if (srv_error != Error::none) error = srv_error;
                }
                write_window_descriptors(device, heap->window + index, rest);
            }
        }
        else
        {
            error = Error::out_of_memory;
            if (error_callback) error_callback("The D3D12 backend has no free address windows for another GPU heap.", false);
        }
        ReleaseSRWLockExclusive(&device->heap_lock);
    }
    if (error != Error::none)
    {
        destroy_gpu_heap({.owner = heap});
        return {};
    }
    return {
        .range = {
            .cpu = static_cast<byte*>(cpu),
            .gpu = reinterpret_cast<byte*>(heap->window * window_size),
            .size = byte_count,
        },
        .owner = heap,
    };
}

void destroy_gpu_heap(const GpuHeap& heap) noexcept
{
    if (!heap.owner) return;
    Device* device = heap.owner->state;
    if (heap.owner->window)
    {
        AcquireSRWLockExclusive(&device->heap_lock);
        for (uint32 index = 0; index < heap.owner->window_count; ++index)
        {
            const uint32 number = heap.owner->window + index;
            if (index) release(device->windows[number].srv_buffer);
            device->windows[number] = {};
            write_window_descriptors(device, number, 0);
        }
        ReleaseSRWLockExclusive(&device->heap_lock);
    }
    release(heap.owner->buffer);
    release(heap.owner->memory);
    delete heap.owner;
}

TextureHeap create_texture_heap(Device* device, uint64 byte_count) noexcept
{
    assert(device && "create_texture_heap called with a null device");
    const D3D12_HEAP_DESC desc{
        .SizeInBytes = byte_count,
        .Properties = {.Type = D3D12_HEAP_TYPE_DEFAULT},
        .Alignment = device->multisample_alignment,
        .Flags = D3D12_HEAP_FLAG_ALLOW_ALL_BUFFERS_AND_TEXTURES | D3D12_HEAP_FLAG_CREATE_NOT_ZEROED,
    };
    ID3D12Heap* heap = nullptr;
    if (error_from_hr(device, device->device->CreateHeap(&desc, IID_PPV_ARGS(&heap)), "CreateHeap (texture heap)", byte_count) != Error::none) return {};
    return {.size = byte_count, .owner = new TextureHeapOwner{.state = device, .heap = heap}};
}

void destroy_texture_heap(const TextureHeap& heap) noexcept
{
    if (!heap.owner) return;
    heap.owner->heap->Release();
    delete heap.owner;
}

namespace
{

// Fills the resource description and the formats its views may use. Depth formats need a typeless resource instead of a list.
uint32 prepare_texture(const Device* device, const TextureDesc& desc, D3D12_RESOURCE_DESC1& output, DXGI_FORMAT (&view_formats)[format_count]) noexcept
{
    assert(desc.sample_count == 1 || (desc.sample_count == 4 && desc.type == TextureType::two_d && desc.mip_levels == 1 &&
        !has_flag(desc.usage, TextureUsage::storage)));
    const TextureFormatInfo info = get_texture_format_info(desc.format);
    DXGI_FORMAT format = to_dxgi(desc.format);
    switch (desc.format)
    {
    case Format::d16_unorm: format = DXGI_FORMAT_R16_TYPELESS; break;
    case Format::d24_unorm:
    case Format::d24_unorm_s8_uint: format = DXGI_FORMAT_R24G8_TYPELESS; break;
    case Format::d32_float: format = DXGI_FORMAT_R32_TYPELESS; break;
    case Format::d32_float_s8_uint: format = DXGI_FORMAT_R32G8X24_TYPELESS; break;
    default: break;
    }
    D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE;
    if (has_flag(desc.usage, TextureUsage::storage)) flags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    if (has_flag(desc.usage, TextureUsage::color_attachment)) flags |= D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    if (has_flag(desc.usage, TextureUsage::depth_stencil_attachment))
    {
        flags |= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        if (!has_flag(desc.usage, TextureUsage::sampled)) flags |= D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE;
    }
    output = {
        .Dimension = desc.type == TextureType::one_d ? D3D12_RESOURCE_DIMENSION_TEXTURE1D
                     : desc.type == TextureType::three_d ? D3D12_RESOURCE_DIMENSION_TEXTURE3D : D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        .Alignment = desc.sample_count > 1 ? device->multisample_alignment : 0,
        .Width = desc.extent.x,
        .Height = desc.extent.y,
        .DepthOrArraySize = static_cast<uint16>(desc.type == TextureType::three_d ? desc.extent.z : desc.layer_count),
        .MipLevels = static_cast<uint16>(desc.mip_levels),
        .Format = format,
        .SampleDesc = {.Count = desc.sample_count},
        .Flags = flags,
    };

    uint32 count = 0;
    const Format srgb_pairs[][2]{
        {Format::rgba8_unorm, Format::rgba8_srgb},
        {Format::bgra8_unorm, Format::bgra8_srgb},
        {Format::bc3_unorm, Format::bc3_srgb},
        {Format::bc7_unorm, Format::bc7_srgb},
        {Format::bc6h_ufloat, Format::bc6h_sfloat},
    };
    for (uint32 value = 0; (desc.mutable_format || desc.srgb_views) && !info.depth && value < format_count; ++value)
    {
        const Format view = static_cast<Format>(value);
        const TextureFormatInfo view_info = get_texture_format_info(view);
        bool compatible = view == desc.format;
        for (uint32 pair = 0; pair < (desc.mutable_format ? 5u : 4u); ++pair)
            compatible |= (srgb_pairs[pair][0] == desc.format && srgb_pairs[pair][1] == view) ||
                (srgb_pairs[pair][1] == desc.format && srgb_pairs[pair][0] == view);
        if (desc.mutable_format && info.block_extent.x == 1 && view_info.block_extent.x == 1 && !view_info.depth && !view_info.stencil)
            compatible |= info.bytes_per_block == view_info.bytes_per_block;
        // Skip formats that no usage of this texture can view.
        const uint32 view_usages = static_cast<uint32>(TextureUsage::sampled | TextureUsage::storage | TextureUsage::color_attachment);
        if (compatible && (device->format_usages[value] & static_cast<uint32>(desc.usage) & view_usages)) view_formats[count++] = to_dxgi(view);
    }
    return count;
}

} // namespace

SizeAlign get_texture_size_align(Device* device, const TextureDesc& desc) noexcept
{
    assert(device && "get_texture_size_align called with a null device");
    D3D12_RESOURCE_DESC1 resource{};
    DXGI_FORMAT view_formats[format_count]{};
    const uint32 view_format_count = prepare_texture(device, desc, resource, view_formats);
    D3D12_RESOURCE_ALLOCATION_INFO info{.SizeInBytes = ~uint64{0}};
    // D3D12 returns a size for extents that it cannot create.
    const uint32 limit = desc.type == TextureType::three_d ? D3D12_REQ_TEXTURE3D_U_V_OR_W_DIMENSION : D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION;
    if (supports_texture_format(device, desc.format, desc.usage) && desc.extent.x <= limit && desc.extent.y <= limit && desc.extent.z <= limit &&
        desc.layer_count <= D3D12_REQ_TEXTURE2D_ARRAY_AXIS_DIMENSION)
    {
        const DXGI_FORMAT* formats = view_formats;
        info = device->device->GetResourceAllocationInfo3(0, 1, &resource, view_format_count ? &view_format_count : nullptr,
                                                          view_format_count ? &formats : nullptr, nullptr);
        report_messages(device);
    }
    if (info.SizeInBytes == ~uint64{0})
    {
        if (error_callback) error_callback("The GPU cannot create the requested texture format, usage, or extent.", false);
        return {};
    }
    return {.size = info.SizeInBytes, .align = info.Alignment};
}

Texture* create_texture(Device* device, const TextureDesc& desc, const TextureHeap& heap, uint64 offset) noexcept
{
    assert(device && heap.owner && heap.owner->state == device);
    D3D12_RESOURCE_DESC1 resource_desc{};
    DXGI_FORMAT view_formats[format_count]{};
    const uint32 view_format_count = prepare_texture(device, desc, resource_desc, view_formats);
    ID3D12Resource* resource = nullptr;
    if (error_from_hr(device, device->device->CreatePlacedResource2(heap.owner->heap, offset, &resource_desc, D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr,
        view_format_count, view_format_count ? view_formats : nullptr, IID_PPV_ARGS(&resource)), "CreatePlacedResource2") != Error::none) return nullptr;
    return new Texture{
        .state = device,
        .resource = resource,
        .extent = desc.extent,
        .mip_levels = desc.mip_levels,
        .layer_count = desc.layer_count,
        .sample_count = desc.sample_count,
        .type = desc.type,
        .format = desc.format,
        .usage = desc.usage,
    };
}

void destroy_texture(Texture* texture) noexcept
{
    if (!texture) return;
    texture->resource->Release();
    delete texture;
}

RenderView* create_render_view(Texture* texture, const RenderViewDesc& desc) noexcept
{
    assert(texture && desc.mip_level < texture->mip_levels && desc.slice < texture->layer_count);
    return new RenderView{
        .texture = texture,
        .format = to_dxgi(desc.format == Format::undefined ? texture->format : desc.format),
        .mip_level = desc.mip_level,
        .slice = desc.slice,
        .width = mip_extent(texture->extent.x, desc.mip_level),
        .height = mip_extent(texture->extent.y, desc.mip_level),
    };
}

void destroy_render_view(RenderView* render_view) noexcept
{
    delete render_view;
}

TextureDescriptorHeap* create_texture_descriptor_heap(Device* device, uint32 capacity) noexcept
{
    assert(device && capacity);
    TextureDescriptorHeap* heap = new TextureDescriptorHeap{.state = device, .capacity = capacity};
    if (create_descriptor_heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, capacity, false, &heap->cpu) != Error::none ||
        create_descriptor_heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, buffer_descriptor_count + capacity, true, &heap->gpu) != Error::none)
    {
        release(heap->cpu);
        delete heap;
        return nullptr;
    }
    AcquireSRWLockExclusive(&device->heap_lock);
    device->device->CopyDescriptorsSimple(buffer_descriptor_count, heap->gpu->GetCPUDescriptorHandleForHeapStart(),
                                          device->buffer_descriptors->GetCPUDescriptorHandleForHeapStart(), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    heap->next = device->texture_heaps;
    if (heap->next) heap->next->previous = heap;
    device->texture_heaps = heap;
    ReleaseSRWLockExclusive(&device->heap_lock);
    return heap;
}

void destroy_texture_descriptor_heap(TextureDescriptorHeap* heap) noexcept
{
    if (!heap) return;
    AcquireSRWLockExclusive(&heap->state->heap_lock);
    (heap->previous ? heap->previous->next : heap->state->texture_heaps) = heap->next;
    if (heap->next) heap->next->previous = heap->previous;
    ReleaseSRWLockExclusive(&heap->state->heap_lock);
    heap->gpu->Release();
    heap->cpu->Release();
    delete heap;
}

void write_texture_descriptor(TextureDescriptorHeap* heap, uint32 index, const Texture* texture, TextureDescriptorType type,
                              const TextureDescriptorDesc& desc) noexcept
{
    assert(heap && texture && index < heap->capacity && heap->state == texture->state);
    Device* device = heap->state;
    const D3D12_CPU_DESCRIPTOR_HANDLE cpu = cpu_descriptor(heap->cpu, index, device->resource_stride);
    const bool stencil = desc.aspect == TextureAspect::stencil;
    const DXGI_FORMAT format = to_shader_format(desc.format == Format::undefined ? texture->format : desc.format, stencil);
    const uint32 layer_count = desc.layer_count ? desc.layer_count : texture->layer_count - desc.base_layer;
    if (type == TextureDescriptorType::sampled)
    {
        const uint32 mip_count = desc.mip_count ? desc.mip_count : texture->mip_levels - desc.base_mip;
        D3D12_SHADER_RESOURCE_VIEW_DESC view{
            .Format = format,
            // Stencil is the second component of its view, but shaders read the first.
            .Shader4ComponentMapping = stencil ? static_cast<uint32>(D3D12_ENCODE_SHADER_4_COMPONENT_MAPPING(1, 4, 4, 5)) // y, 0, 0, 1
                                               : D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        };
        switch (texture->type)
        {
        case TextureType::one_d:
            view.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1D;
            view.Texture1D = {.MostDetailedMip = desc.base_mip, .MipLevels = mip_count};
            break;
        case TextureType::two_d:
            if (texture->sample_count > 1) view.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMS;
            else
            {
                view.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
                view.Texture2D = {.MostDetailedMip = desc.base_mip, .MipLevels = mip_count, .PlaneSlice = stencil};
            }
            break;
        case TextureType::two_d_array:
            view.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
            view.Texture2DArray = {.MostDetailedMip = desc.base_mip, .MipLevels = mip_count, .FirstArraySlice = desc.base_layer, .ArraySize = layer_count,
                                   .PlaneSlice = stencil};
            break;
        case TextureType::three_d:
            view.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
            view.Texture3D = {.MostDetailedMip = desc.base_mip, .MipLevels = mip_count};
            break;
        case TextureType::cube:
            view.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
            view.TextureCube = {.MostDetailedMip = desc.base_mip, .MipLevels = mip_count};
            break;
        case TextureType::cube_array:
            view.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBEARRAY;
            view.TextureCubeArray = {.MostDetailedMip = desc.base_mip, .MipLevels = mip_count, .First2DArrayFace = desc.base_layer,
                .NumCubes = layer_count / 6};
            break;
        }
        device->device->CreateShaderResourceView(texture->resource, &view, cpu);
    }
    else
    {
        D3D12_UNORDERED_ACCESS_VIEW_DESC view{.Format = format};
        switch (texture->type)
        {
        case TextureType::one_d:
            view.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
            view.Texture1D = {.MipSlice = desc.base_mip};
            break;
        case TextureType::two_d:
            view.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            view.Texture2D = {.MipSlice = desc.base_mip};
            break;
        case TextureType::three_d:
            view.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            view.Texture3D = {.MipSlice = desc.base_mip, .WSize = ~0u};
            break;
        case TextureType::two_d_array: // Shaders write cube faces as array layers.
        case TextureType::cube:
        case TextureType::cube_array:
            view.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            view.Texture2DArray = {.MipSlice = desc.base_mip, .FirstArraySlice = desc.base_layer, .ArraySize = layer_count};
            break;
        }
        device->device->CreateUnorderedAccessView(texture->resource, nullptr, &view, cpu);
    }
    device->device->CopyDescriptorsSimple(1, cpu_descriptor(heap->gpu, buffer_descriptor_count + index, device->resource_stride), cpu,
                                          D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
}

void copy_texture_descriptors(const TextureDescriptorHeap* source, uint32 source_index, TextureDescriptorHeap* destination, uint32 destination_index,
                              uint32 count) noexcept
{
    assert(source && destination && source->state == destination->state);
    assert(source_index <= source->capacity && count <= source->capacity - source_index);
    assert(destination_index <= destination->capacity && count <= destination->capacity - destination_index);
    if (!count || (source == destination && source_index == destination_index)) return;
    // Ranges of one heap may overlap, which D3D12 does not allow in one copy.
    const Device* device = source->state;
    for (uint32 step = 0; step < count; ++step)
    {
        const uint32 index = source == destination && source_index < destination_index ? count - 1 - step : step;
        device->device->CopyDescriptorsSimple(1, cpu_descriptor(destination->cpu, destination_index + index, device->resource_stride),
                                              cpu_descriptor(source->cpu, source_index + index, device->resource_stride),
                                                  D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    }
    device->device->CopyDescriptorsSimple(count, cpu_descriptor(destination->gpu, buffer_descriptor_count + destination_index, device->resource_stride),
                                          cpu_descriptor(destination->cpu, destination_index, device->resource_stride), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
}

SamplerDescriptorHeap* create_sampler_descriptor_heap(Device* device, uint32 capacity) noexcept
{
    assert(device && capacity);
    if (capacity > D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE)
    {
        if (error_callback) error_callback("Sampler descriptor capacity exceeds D3D12's limit of 2048.", false);
        return nullptr;
    }
    SamplerDescriptorHeap* heap = new SamplerDescriptorHeap{.state = device, .capacity = capacity};
    if (create_descriptor_heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, capacity, false, &heap->cpu) != Error::none ||
        create_descriptor_heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, capacity, true, &heap->gpu) != Error::none)
    {
        release(heap->cpu);
        delete heap;
        return nullptr;
    }
    return heap;
}

void destroy_sampler_descriptor_heap(SamplerDescriptorHeap* heap) noexcept
{
    if (!heap) return;
    heap->gpu->Release();
    heap->cpu->Release();
    delete heap;
}

void write_sampler_descriptor(SamplerDescriptorHeap* heap, uint32 index, const SamplerDesc& desc) noexcept
{
    assert(heap && index < heap->capacity);
    const D3D12_FILTER_REDUCTION_TYPE reduction = desc.compare_enabled ? D3D12_FILTER_REDUCTION_TYPE_COMPARISON : D3D12_FILTER_REDUCTION_TYPE_STANDARD;
    const D3D12_SAMPLER_DESC sampler{
        .Filter = desc.anisotropic ? D3D12_ENCODE_ANISOTROPIC_FILTER(reduction)
                                   : D3D12_ENCODE_BASIC_FILTER(static_cast<uint32>(desc.min_filter), static_cast<uint32>(desc.mag_filter),
                                                               static_cast<uint32>(desc.mip_filter), reduction),
        .AddressU = static_cast<D3D12_TEXTURE_ADDRESS_MODE>(static_cast<uint32>(desc.address_u) + 1),
        .AddressV = static_cast<D3D12_TEXTURE_ADDRESS_MODE>(static_cast<uint32>(desc.address_v) + 1),
        .AddressW = static_cast<D3D12_TEXTURE_ADDRESS_MODE>(static_cast<uint32>(desc.address_w) + 1),
        .MaxAnisotropy = desc.anisotropic ? 4u : 1u,
        .ComparisonFunc = desc.compare_enabled ? static_cast<D3D12_COMPARISON_FUNC>(static_cast<uint32>(desc.compare) + 1) : D3D12_COMPARISON_FUNC_NEVER,
        .MaxLOD = D3D12_FLOAT32_MAX,
    };
    const Device* device = heap->state;
    const D3D12_CPU_DESCRIPTOR_HANDLE cpu = cpu_descriptor(heap->cpu, index, device->sampler_stride);
    device->device->CreateSampler(&sampler, cpu);
    device->device->CopyDescriptorsSimple(1, cpu_descriptor(heap->gpu, index, device->sampler_stride), cpu, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
}

void copy_sampler_descriptors(const SamplerDescriptorHeap* source, uint32 source_index, SamplerDescriptorHeap* destination, uint32 destination_index,
                              uint32 count) noexcept
{
    assert(source && destination && source->state == destination->state);
    assert(source_index <= source->capacity && count <= source->capacity - source_index);
    assert(destination_index <= destination->capacity && count <= destination->capacity - destination_index);
    if (!count || (source == destination && source_index == destination_index)) return;
    const Device* device = source->state;
    for (uint32 step = 0; step < count; ++step)
    {
        const uint32 index = source == destination && source_index < destination_index ? count - 1 - step : step;
        device->device->CopyDescriptorsSimple(1, cpu_descriptor(destination->cpu, destination_index + index, device->sampler_stride),
                                              cpu_descriptor(source->cpu, source_index + index, device->sampler_stride), D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
    }
    device->device->CopyDescriptorsSimple(count, cpu_descriptor(destination->gpu, destination_index, device->sampler_stride),
                                          cpu_descriptor(destination->cpu, destination_index, device->sampler_stride), D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
}

namespace
{

// Bits of a packed DepthStencilState. The zero state disables both tests.
constexpr uint64 depth_state_bits = 0x1f; // Test, write, 3 bits of comparison.
constexpr uint64 stencil_state_bits = ((uint64{1} << 41) - 1) << 5; // Test, two 8-bit masks, 12 bits for each face.

bool check_shader(const ShaderStage& stage) noexcept
{
    if (stage.code.data && stage.code.size >= 4 && !memcmp(stage.code.data, "DXBC", 4)) return true;
    if (error_callback) error_callback("The D3D12 backend requires a DXIL container for every shader stage.", false);
    return false;
}

HRESULT create_variant(const PSO* pso, uint64 state, ID3D12PipelineState** pipeline) noexcept
{
    const uint64 front = state >> 22;
    const uint64 back = state >> 34;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC desc = pso->desc;
    desc.DepthStencilState = {
        .DepthEnable = static_cast<BOOL>(state & 1),
        .DepthWriteMask = state >> 1 & 1 ? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO,
        .DepthFunc = static_cast<D3D12_COMPARISON_FUNC>((state >> 2 & 7) + 1),
        .StencilEnable = static_cast<BOOL>(state >> 5 & 1),
        .StencilReadMask = static_cast<uint8>(state >> 6),
        .StencilWriteMask = static_cast<uint8>(state >> 14),
        .FrontFace = {
            .StencilFailOp = static_cast<D3D12_STENCIL_OP>((front >> 3 & 7) + 1),
            .StencilDepthFailOp = static_cast<D3D12_STENCIL_OP>((front >> 9 & 7) + 1),
            .StencilPassOp = static_cast<D3D12_STENCIL_OP>((front >> 6 & 7) + 1),
            .StencilFunc = static_cast<D3D12_COMPARISON_FUNC>((front & 7) + 1),
        },
        .BackFace = {
            .StencilFailOp = static_cast<D3D12_STENCIL_OP>((back >> 3 & 7) + 1),
            .StencilDepthFailOp = static_cast<D3D12_STENCIL_OP>((back >> 9 & 7) + 1),
            .StencilPassOp = static_cast<D3D12_STENCIL_OP>((back >> 6 & 7) + 1),
            .StencilFunc = static_cast<D3D12_COMPARISON_FUNC>((back & 7) + 1),
        },
    };
    return pso->state->device->CreateGraphicsPipelineState(&desc, IID_PPV_ARGS(pipeline));
}

} // namespace

PSO* create_graphics_pso(Device* device, const GraphicsPSODesc& desc) noexcept
{
    assert(device && "PSO creation called with a null device");
    assert((desc.color_targets.size == 0 || desc.color_targets.data) && desc.color_targets.size <= max_color_attachments);
    if (!check_shader(desc.vertex) || (desc.fragment.code.size && !check_shader(desc.fragment))) return nullptr;

    // Later variants need the shaders again.
    PSO* pso = new PSO{.state = device, .code = new byte[desc.vertex.code.size + desc.fragment.code.size]};
    memcpy(pso->code, desc.vertex.code.data, desc.vertex.code.size);
    if (desc.fragment.code.size) memcpy(pso->code + desc.vertex.code.size, desc.fragment.code.data, desc.fragment.code.size);
    if (desc.depth_format != Format::undefined) pso->depth_stencil_mask |= depth_state_bits;
    if (desc.stencil_format != Format::undefined) pso->depth_stencil_mask |= stencil_state_bits;
    const RasterizationState& raster = desc.rasterization;
    pso->desc = {
        .pRootSignature = device->root_signature,
        .VS = {.pShaderBytecode = pso->code, .BytecodeLength = desc.vertex.code.size},
        .PS = {.pShaderBytecode = desc.fragment.code.size ? pso->code + desc.vertex.code.size : nullptr, .BytecodeLength = desc.fragment.code.size},
        .BlendState = {.IndependentBlendEnable = TRUE},
        .SampleMask = ~0u,
        .RasterizerState = {
            .FillMode = raster.wireframe ? D3D12_FILL_MODE_WIREFRAME : D3D12_FILL_MODE_SOLID,
            // Winding is judged on the screen, after the viewport, as on Vulkan.
            .CullMode = raster.cull == CullMode::none ? D3D12_CULL_MODE_NONE : D3D12_CULL_MODE_BACK,
            .FrontCounterClockwise = raster.cull != CullMode::counter_clockwise,
            .DepthBias = static_cast<int32>(lroundf(raster.depth_bias_constant)),
            .DepthBiasClamp = raster.depth_bias_clamp,
            .SlopeScaledDepthBias = raster.depth_bias_slope,
            .DepthClipEnable = !raster.depth_clamp,
        },
        .PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        .NumRenderTargets = static_cast<uint32>(desc.color_targets.size),
        .DSVFormat = to_dxgi(desc.depth_format != Format::undefined ? desc.depth_format : desc.stencil_format),
        .SampleDesc = {.Count = raster.sample_count},
    };
    for (size_t index = 0; index < desc.color_targets.size; ++index)
    {
        const ColorTargetDesc& target = desc.color_targets.data[index];
        pso->desc.RTVFormats[index] = to_dxgi(target.format);
        pso->desc.BlendState.RenderTarget[index] = {
            .BlendEnable = target.blend.enabled,
            .SrcBlend = to_d3d12(target.blend.color.source, false),
            .DestBlend = to_d3d12(target.blend.color.destination, false),
            .BlendOp = static_cast<D3D12_BLEND_OP>(static_cast<uint32>(target.blend.color.operation) + 1),
            .SrcBlendAlpha = to_d3d12(target.blend.alpha.source, true),
            .DestBlendAlpha = to_d3d12(target.blend.alpha.destination, true),
            .BlendOpAlpha = static_cast<D3D12_BLEND_OP>(static_cast<uint32>(target.blend.alpha.operation) + 1),
            .LogicOp = D3D12_LOGIC_OP_NOOP,
            .RenderTargetWriteMask = target.write_mask,
        };
    }
    // A render pass starts with both tests disabled. This variant also reports invalid shaders and state now rather than at the first draw.
    pso->variants = new PSOVariant;
    if (error_from_hr(device, create_variant(pso, 0, &pso->variants->pipeline), "CreateGraphicsPipelineState") != Error::none)
    {
        destroy_pso(pso);
        return nullptr;
    }
    return pso;
}

PSO* create_mesh_pso(Device*, const MeshPSODesc&) noexcept
{
    if (error_callback) error_callback("The D3D12 backend does not implement mesh shaders.", false);
    return nullptr;
}

PSO* create_compute_pso(Device* device, const ShaderStage& compute) noexcept
{
    assert(device && "create_compute_pso called with a null device");
    if (!check_shader(compute)) return nullptr;
    const D3D12_COMPUTE_PIPELINE_STATE_DESC desc{
        .pRootSignature = device->root_signature,
        .CS = {.pShaderBytecode = compute.code.data, .BytecodeLength = compute.code.size},
    };
    PSO* pso = new PSO{.state = device, .compute = true, .variants = new PSOVariant};
    if (error_from_hr(device, device->device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&pso->variants->pipeline)),
        "CreateComputePipelineState") != Error::none)
    {
        destroy_pso(pso);
        return nullptr;
    }
    return pso;
}

void destroy_pso(PSO* pso) noexcept
{
    if (!pso) return;
    while (PSOVariant* variant = pso->variants)
    {
        pso->variants = variant->next;
        release(variant->pipeline);
        delete variant;
    }
    delete[] pso->code;
    delete pso;
}

CommandPool* create_command_pool(Device* device, uint32 queue_index) noexcept
{
    assert(device && queue_index < device->caps.queue_count && "create_command_pool requires an available queue index");
    (void)queue_index;
    return new CommandPool{.state = device};
}

namespace
{

void destroy_command_buffer(CommandBuffer* commands) noexcept
{
    release(commands->timestamp_results);
    release(commands->timestamp_heap);
    release(commands->depth_target);
    release(commands->render_targets);
    release(commands->list);
    release(commands->allocator);
    free(commands->timestamp_destinations);
    delete commands;
}

} // namespace

void destroy_command_pool(CommandPool* pool) noexcept
{
    if (!pool) return;
    while (CommandBuffer* commands = pool->first)
    {
        pool->first = commands->next;
        destroy_command_buffer(commands);
    }
    delete pool;
}

void reset_command_pool(CommandPool* pool) noexcept
{
    assert(pool);
    for (CommandBuffer* commands = pool->first; commands; commands = commands->next)
    {
        // An allocator cannot be reset while its list records.
        if (commands->recording) commands->list->Close();
        if (commands->used) require_hr(pool->state, commands->allocator->Reset(), "ID3D12CommandAllocator::Reset");
        commands->used = false;
        commands->recording = false;
        commands->submitted = false;
        commands->timestamp_count = 0;
    }
    pool->next_buffer = pool->first;
}

void read_timestamps(CommandPool* pool) noexcept
{
    assert(pool);
    for (CommandBuffer* commands = pool->first; commands; commands = commands->next)
    {
        if (!commands->submitted) continue;
        for (uint32 index = 0; index < commands->timestamp_count; ++index) *commands->timestamp_destinations[index] = commands->timestamps[index];
        commands->timestamp_count = 0;
    }
}

CommandBuffer* begin_commands(CommandPool* pool) noexcept
{
    assert(pool);
    Device* device = pool->state;
    CommandBuffer* commands = pool->next_buffer;
    if (commands) pool->next_buffer = commands->next;
    else
    {
        // An allocator serves one open list at a time, but several buffers of a pool may record alternately.
        commands = new CommandBuffer{.state = device};
        Error error = error_from_hr(device, device->device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&commands->allocator)),
                                    "CreateCommandAllocator");
        if (error == Error::none)
            error = error_from_hr(device, device->device->CreateCommandList1(0, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_FLAG_NONE,
                                                                             IID_PPV_ARGS(&commands->list)), "CreateCommandList1");
        // Commands copy these descriptors when they are recorded, so each render pass overwrites them.
        if (error == Error::none) error = create_descriptor_heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, max_color_attachments, false,
            &commands->render_targets);
        if (error == Error::none) error = create_descriptor_heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1, false, &commands->depth_target);
        if (error == Error::none && device->timestamp_query_count)
        {
            const D3D12_QUERY_HEAP_DESC query_desc{.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP, .Count = device->timestamp_query_count};
            error = error_from_hr(device, device->device->CreateQueryHeap(&query_desc, IID_PPV_ARGS(&commands->timestamp_heap)), "CreateQueryHeap");
            if (error == Error::none)
                error = create_readback_buffer(device, sizeof(uint64) * device->timestamp_query_count, &commands->timestamp_results);
            void* mapped = nullptr;
            if (error == Error::none) error = error_from_hr(device, commands->timestamp_results->Map(0, nullptr, &mapped), "ID3D12Resource::Map");
            commands->timestamps = static_cast<const uint64*>(mapped);
            commands->timestamp_destinations = static_cast<uint64**>(malloc(sizeof(uint64*) * device->timestamp_query_count));
        }
        if (error != Error::none)
        {
            destroy_command_buffer(commands);
            return nullptr;
        }
        if (pool->last) pool->last->next = commands;
        else pool->first = commands;
        pool->last = commands;
    }
    require_hr(device, commands->list->Reset(commands->allocator, nullptr), "ID3D12GraphicsCommandList::Reset");
    commands->list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    commands->used = true;
    commands->recording = true;
    commands->submitted = false;
    commands->timestamp_count = 0;
    commands->before = commands->after = Stage::none;
    commands->before_access = commands->after_access = Access::none;
    commands->heaps[0] = device->default_textures->gpu;
    commands->heaps[1] = device->default_samplers->gpu;
    commands->heaps_changed = true;
    commands->pso = nullptr;
    commands->queries = nullptr;
    commands->query_count = 0;
    return commands;
}

void end_commands(CommandBuffer* commands) noexcept
{
    assert(commands && commands->recording);
    flush_barriers(commands);
    if (commands->timestamp_count)
        commands->list->ResolveQueryData(commands->timestamp_heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, commands->timestamp_count, commands->timestamp_results, 0);
    commands->recording = false;
    require_hr(commands->state, commands->list->Close(), "ID3D12GraphicsCommandList::Close");
}

void submit(Device* device, const SubmitDesc& desc, uint32 queue_index) noexcept
{
    assert(device && queue_index < device->caps.queue_count && "submit requires an available queue index");
    (void)queue_index;
    assert((desc.commands.data || desc.commands.size == 0) && (desc.waits.data || desc.waits.size == 0) && desc.completion.semaphore);
    for (size_t index = 0; index < desc.waits.size; ++index)
        require_hr(device, device->queue->Wait(desc.waits.data[index].semaphore->fence, desc.waits.data[index].value), "ID3D12CommandQueue::Wait");
    for (size_t first = 0; first < desc.commands.size;)
    {
        ID3D12CommandList* lists[64];
        uint32 count = 0;
        for (; first < desc.commands.size && count < 64; ++first)
        {
            CommandBuffer* commands = desc.commands.data[first];
            assert(commands && !commands->recording && !commands->submitted);
            commands->submitted = true;
            lists[count++] = commands->list;
        }
        device->queue->ExecuteCommandLists(count, lists);
    }
    require_hr(device, device->queue->Signal(desc.completion.semaphore->fence, desc.completion.value), "ID3D12CommandQueue::Signal");
    require_hr(device, device->device->GetDeviceRemovedReason(), "ID3D12CommandQueue::ExecuteCommandLists");
}

void set_texture_descriptor_heap(CommandBuffer* commands, TextureDescriptorHeap* heap) noexcept
{
    assert(commands && heap && commands->state == heap->state);
    commands->heaps[0] = heap->gpu;
    commands->heaps_changed = true;
}

void set_sampler_descriptor_heap(CommandBuffer* commands, SamplerDescriptorHeap* heap) noexcept
{
    assert(commands && heap && commands->state == heap->state);
    commands->heaps[1] = heap->gpu;
    commands->heaps_changed = true;
}

void initialize_texture(CommandBuffer* commands, Texture* texture) noexcept
{
    assert(commands && texture && commands->state == texture->state);
    // The discard can write aliased storage and must follow the caller's memory dependency.
    flush_barriers(commands);
    D3D12_TEXTURE_BARRIER barrier{
        .SyncBefore = D3D12_BARRIER_SYNC_ALL,
        .SyncAfter = D3D12_BARRIER_SYNC_ALL,
        .AccessBefore = D3D12_BARRIER_ACCESS_NO_ACCESS,
        .AccessAfter = D3D12_BARRIER_ACCESS_COMMON,
        .LayoutBefore = D3D12_BARRIER_LAYOUT_UNDEFINED,
        .LayoutAfter = texture->layout,
        .pResource = texture->resource,
        .Subresources = {.IndexOrFirstMipLevel = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES},
    };
    // Only writable textures have metadata, which D3D12 initializes in the layout for writing.
    D3D12_BARRIER_LAYOUT write_layout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    if (has_flag(texture->usage, TextureUsage::storage)) write_layout = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
    if (has_flag(texture->usage, TextureUsage::color_attachment)) write_layout = D3D12_BARRIER_LAYOUT_RENDER_TARGET;
    if (has_flag(texture->usage, TextureUsage::depth_stencil_attachment)) write_layout = D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE;
    if (write_layout != D3D12_BARRIER_LAYOUT_UNDEFINED)
    {
        barrier.LayoutAfter = write_layout;
        record_texture_barriers(commands, &barrier, 1);
        commands->list->DiscardResource(texture->resource, nullptr);
        barrier.AccessBefore = D3D12_BARRIER_ACCESS_COMMON;
        barrier.LayoutBefore = write_layout;
        barrier.LayoutAfter = texture->layout;
    }
    record_texture_barriers(commands, &barrier, 1);
}

void copy_memory(CommandBuffer* commands, GpuRange source, GpuRange destination) noexcept
{
    assert(commands && source.size <= destination.size);
    flush_barriers(commands);
    const uint64 from = reinterpret_cast<uintptr>(source.gpu);
    const uint64 to = reinterpret_cast<uintptr>(destination.gpu);
    const Window& source_window = commands->state->windows[from / window_size];
    const Window& destination_window = commands->state->windows[to / window_size];
    commands->list->CopyBufferRegion(destination_window.buffer, destination_window.offset + to % window_size, source_window.buffer,
                                     source_window.offset + from % window_size, source.size);
}

namespace
{

void copy_texture(CommandBuffer* commands, const Texture* texture, GpuRange memory, const TextureCopyDesc& copy, bool upload) noexcept
{
    assert(commands && texture && commands->state == texture->state);
    flush_barriers(commands);
    const TextureFormatInfo info = get_texture_format_info(texture->format);
    const uint32x3 block = {.x = info.block_extent.x, .y = info.block_extent.y, .z = 1};
    const uint32 width = copy.extent.x ? copy.extent.x : mip_extent(texture->extent.x, copy.mip_level) - copy.offset.x;
    const uint32 height = copy.extent.y ? copy.extent.y : mip_extent(texture->extent.y, copy.mip_level) - copy.offset.y;
    const uint32 depth = copy.extent.z ? copy.extent.z : mip_extent(texture->extent.z, copy.mip_level) - copy.offset.z;
    const uint32 slice_count = copy.slice_count ? copy.slice_count : texture->layer_count - copy.base_slice;
    // Compressed copies cover whole blocks, also past the edge of a small mip.
    const uint32 columns = (width + block.x - 1) / block.x;
    const uint32 rows = (height + block.y - 1) / block.y;
    const uint64 row_pitch = copy.row_pitch_bytes ? copy.row_pitch_bytes : uint64(columns) * info.bytes_per_block;
    const uint64 slice_pitch = copy.slice_pitch_bytes ? copy.slice_pitch_bytes : row_pitch * rows;
    const uint64 address = reinterpret_cast<uintptr>(memory.gpu);
    const Window& window = commands->state->windows[address / window_size];
    D3D12_TEXTURE_COPY_LOCATION texture_location{.pResource = texture->resource, .Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    D3D12_TEXTURE_COPY_LOCATION memory_location{
        .pResource = window.buffer,
        .Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        .PlacedFootprint = {
            .Footprint = {
                // The planes of a combined resource copy as typeless words.
                .Format = texture->format == Format::d24_unorm ? DXGI_FORMAT_R32_TYPELESS : to_shader_format(texture->format, false),
                .Width = columns * block.x,
                .Height = rows * block.y,
                .Depth = 1,
                .RowPitch = static_cast<uint32>(row_pitch),
            },
        },
    };
    // Array layers and depth slices are both one slice pitch apart. A copy of its own for each allows any pitch.
    for (uint32 index = 0; index < slice_count * depth; ++index)
    {
        const uint32 z = copy.offset.z + index % depth;
        texture_location.SubresourceIndex = copy.mip_level + (copy.base_slice + index / depth) * texture->mip_levels;
        memory_location.PlacedFootprint.Offset = window.offset + address % window_size + index * slice_pitch;
        if (upload) commands->list->CopyTextureRegion(&texture_location, copy.offset.x, copy.offset.y, z, &memory_location, nullptr);
        else
        {
            const D3D12_BOX box{
                .left = copy.offset.x,
                .top = copy.offset.y,
                .front = z,
                .right = copy.offset.x + columns * block.x,
                .bottom = copy.offset.y + rows * block.y,
                .back = z + 1,
            };
            commands->list->CopyTextureRegion(&memory_location, 0, 0, 0, &texture_location, &box);
        }
    }
}

} // namespace

void copy_memory_to_texture(CommandBuffer* commands, GpuRange source, Texture* destination, const TextureCopyDesc& copy) noexcept
{
    copy_texture(commands, destination, source, copy, true);
}

void copy_texture_to_memory(CommandBuffer* commands, Texture* source, GpuRange destination, const TextureCopyDesc& copy) noexcept
{
    copy_texture(commands, source, destination, copy, false);
}

void barrier(CommandBuffer* commands, Stage before, Access before_access, Stage after, Access after_access) noexcept
{
    assert(commands);
    // Barriers in one call do not chain; merge scopes to preserve consecutive dependencies.
    commands->before = commands->before | before;
    commands->after = commands->after | after;
    commands->before_access = commands->before_access | before_access;
    commands->after_access = commands->after_access | after_access;
}

// D3D12 timestamps have no stage: they follow all preceding commands.
void write_timestamp(CommandBuffer* commands, uint64* cpu_destination, Stage) noexcept
{
    assert(commands);
    if (!commands->timestamp_heap) return;
    assert(cpu_destination && commands->timestamp_count < commands->state->timestamp_query_count);
    flush_barriers(commands);
    commands->timestamp_destinations[commands->timestamp_count] = cpu_destination;
    commands->list->EndQuery(commands->timestamp_heap, D3D12_QUERY_TYPE_TIMESTAMP, commands->timestamp_count++);
}

FragmentQueries* create_fragment_queries(Device* device, uint32 count) noexcept
{
    assert(device && count);
    FragmentQueries* queries = new FragmentQueries{.state = device, .count = count};
    const D3D12_QUERY_HEAP_DESC desc{.Type = D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, .Count = count};
    void* mapped = nullptr;
    if (error_from_hr(device, device->device->CreateQueryHeap(&desc, IID_PPV_ARGS(&queries->heap)), "CreateQueryHeap") != Error::none ||
        create_readback_buffer(device, sizeof(D3D12_QUERY_DATA_PIPELINE_STATISTICS) * uint64(count), &queries->results) != Error::none ||
        error_from_hr(device, queries->results->Map(0, nullptr, &mapped), "ID3D12Resource::Map") != Error::none)
    {
        destroy_fragment_queries(queries);
        return nullptr;
    }
    queries->mapped = static_cast<const D3D12_QUERY_DATA_PIPELINE_STATISTICS*>(mapped);
    return queries;
}

void destroy_fragment_queries(FragmentQueries* queries) noexcept
{
    if (!queries) return;
    release(queries->results);
    release(queries->heap);
    delete queries;
}

void reset_fragment_queries([[maybe_unused]] CommandBuffer* commands, [[maybe_unused]] FragmentQueries* queries) noexcept
{
    // Beginning a D3D12 query resets it.
    assert(commands && queries && commands->state == queries->state);
}

void begin_fragment_query(CommandBuffer* commands, FragmentQueries* queries, uint32 index) noexcept
{
    assert(commands && queries && commands->state == queries->state && index < queries->count);
    commands->list->BeginQuery(queries->heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, index);
}

namespace
{

void resolve_fragment_queries(CommandBuffer* commands) noexcept
{
    if (commands->query_count)
        commands->list->ResolveQueryData(commands->queries->heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, commands->first_query, commands->query_count,
                                         commands->queries->results, commands->first_query * sizeof(D3D12_QUERY_DATA_PIPELINE_STATISTICS));
    commands->query_count = 0;
}

} // namespace

void end_fragment_query(CommandBuffer* commands, FragmentQueries* queries, uint32 index) noexcept
{
    assert(commands && queries && commands->state == queries->state && index < queries->count);
    commands->list->EndQuery(queries->heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, index);
    // Resolve adjacent queries together after the pass instead of interrupting it.
    if (queries != commands->queries || index != commands->first_query + commands->query_count) resolve_fragment_queries(commands);
    if (!commands->query_count)
    {
        commands->queries = queries;
        commands->first_query = index;
    }
    ++commands->query_count;
}

void read_fragment_queries(FragmentQueries* queries, Span<uint64> results) noexcept
{
    assert(queries && results.data && results.size && results.size <= queries->count);
    for (size_t index = 0; index < results.size; ++index) results.data[index] = queries->mapped[index].PSInvocations;
}

void begin_render_pass(CommandBuffer* commands, const RenderingDesc& desc, RenderingFlags flags) noexcept
{
    assert(commands && (desc.colors.size == 0 || desc.colors.data) && desc.colors.size <= max_color_attachments);
    assert((!desc.depth.render_view || !desc.stencil.render_view || desc.depth.render_view->texture == desc.stencil.render_view->texture) &&
           "depth and stencil attachments share one D3D12 view");
    flush_barriers(commands);
    ID3D12GraphicsCommandList8* list = commands->list;
    const RenderView* depth = desc.depth.render_view ? desc.depth.render_view : desc.stencil.render_view;
    const RenderView* area_view = desc.colors.size ? desc.colors.data[0].render_view : depth;
    assert(area_view && "begin_render_pass requires an attachment to determine the render area");
    commands->color_count = static_cast<uint32>(desc.colors.size);
    commands->depth = depth;
    // Load and store operations apply to the render area. Discards are only a hint, so omit them for larger attachments.
    const bool whole_depth = depth && depth->width == area_view->width && depth->height == area_view->height;
    commands->discard_depth = whole_depth && desc.depth.render_view && desc.depth.store == StoreOp::discard;
    commands->discard_stencil = whole_depth && desc.stencil.render_view && desc.stencil.store == StoreOp::discard;
    const D3D12_RECT area{.right = static_cast<int32>(area_view->width), .bottom = static_cast<int32>(area_view->height)};
    commands->suspending = has_flag(flags, RenderingFlags::suspending);

    // The caller's barrier made earlier writes available and ends in the draw scope. Chain the layout transitions to it. After initialize_texture
    // D3D12 asks for a scope as wide as that one's, but its transition blocks all later work, including this one.
    D3D12_TEXTURE_BARRIER barriers[max_color_attachments + 1];
    uint32 barrier_count = 0;
    for (uint32 index = 0; index < commands->color_count; ++index)
    {
        const ColorAttachment& attachment = desc.colors.data[index];
        const RenderView& view = *attachment.render_view;
        commands->colors[index] = &view;
        commands->resolves[index] = attachment.resolve;
        const bool whole = view.width == area_view->width && view.height == area_view->height;
        assert((whole || !attachment.resolve) && "a resolve covers whole attachments");
        commands->discard_color[index] = whole && attachment.store == StoreOp::discard;
        D3D12_RENDER_TARGET_VIEW_DESC view_desc{.Format = view.format, .ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DMS};
        if (view.texture->sample_count == 1)
        {
            view_desc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
            view_desc.Texture2DArray = {.MipSlice = view.mip_level, .FirstArraySlice = view.slice, .ArraySize = 1};
        }
        commands->state->device->CreateRenderTargetView(view.texture->resource, &view_desc,
                                                        cpu_descriptor(commands->render_targets, index, commands->state->render_target_stride));
        barriers[barrier_count++] = attachment_barrier(view, D3D12_BARRIER_SYNC_DRAW, D3D12_BARRIER_SYNC_RENDER_TARGET, D3D12_BARRIER_ACCESS_COMMON,
                                                       D3D12_BARRIER_ACCESS_RENDER_TARGET, view.texture->layout, D3D12_BARRIER_LAYOUT_RENDER_TARGET);
    }
    if (depth)
    {
        D3D12_DEPTH_STENCIL_VIEW_DESC view_desc{.Format = depth->format, .ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DMS};
        if (depth->texture->sample_count == 1)
        {
            view_desc.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DARRAY;
            view_desc.Texture2DArray = {.MipSlice = depth->mip_level, .FirstArraySlice = depth->slice, .ArraySize = 1};
        }
        commands->state->device->CreateDepthStencilView(depth->texture->resource, &view_desc, commands->depth_target->GetCPUDescriptorHandleForHeapStart());
        barriers[barrier_count++] = attachment_barrier(*depth, D3D12_BARRIER_SYNC_DRAW, D3D12_BARRIER_SYNC_DEPTH_STENCIL, D3D12_BARRIER_ACCESS_COMMON,
                                                       D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE, depth->texture->layout,
                                                           D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE);
    }
    const D3D12_CPU_DESCRIPTOR_HANDLE color_target = commands->render_targets->GetCPUDescriptorHandleForHeapStart();
    const D3D12_CPU_DESCRIPTOR_HANDLE depth_target = commands->depth_target->GetCPUDescriptorHandleForHeapStart();
    if (!has_flag(flags, RenderingFlags::resuming))
    {
        record_texture_barriers(commands, barriers, barrier_count);
        for (uint32 index = 0; index < commands->color_count; ++index)
        {
            const ColorAttachment& attachment = desc.colors.data[index];
            const RenderView& view = *attachment.render_view;
            const bool whole = view.width == area_view->width && view.height == area_view->height;
            if (attachment.load == LoadOp::clear)
                list->ClearRenderTargetView(cpu_descriptor(commands->render_targets, index, commands->state->render_target_stride), &attachment.clear.x,
                                            whole ? 0 : 1, whole ? nullptr : &area);
            const D3D12_DISCARD_REGION region{.FirstSubresource = subresource(view), .NumSubresources = 1};
            if (whole && attachment.load == LoadOp::discard) list->DiscardResource(view.texture->resource, &region);
        }
        D3D12_CLEAR_FLAGS clear = {};
        if (desc.depth.render_view && desc.depth.load == LoadOp::clear) clear |= D3D12_CLEAR_FLAG_DEPTH;
        if (desc.stencil.render_view && desc.stencil.load == LoadOp::clear) clear |= D3D12_CLEAR_FLAG_STENCIL;
        if (clear)
            list->ClearDepthStencilView(depth_target, clear, desc.depth.clear, desc.stencil.clear, whole_depth ? 0 : 1, whole_depth ? nullptr : &area);
        const bool discard[]{whole_depth && desc.depth.render_view && desc.depth.load == LoadOp::discard,
                             whole_depth && desc.stencil.render_view && desc.stencil.load == LoadOp::discard};
        for (uint32 plane = 0; plane < 2; ++plane)
        {
            if (!discard[plane]) continue;
            const D3D12_DISCARD_REGION region{.FirstSubresource = subresource(*depth, plane), .NumSubresources = 1};
            list->DiscardResource(depth->texture->resource, &region);
        }
    }
    list->OMSetRenderTargets(commands->color_count, commands->color_count ? &color_target : nullptr, TRUE, depth ? &depth_target : nullptr);

    commands->pso = nullptr;
    set_viewport(commands, {.width = static_cast<float>(area_view->width), .height = static_cast<float>(area_view->height)});
    set_scissor(commands, {.width = area_view->width, .height = area_view->height});
    set_depth_stencil(commands, {});
}

void end_render_pass(CommandBuffer* commands) noexcept
{
    assert(commands);
    flush_barriers(commands);
    resolve_fragment_queries(commands);
    commands->pso = nullptr;
    if (commands->suspending) return;
    ID3D12GraphicsCommandList8* list = commands->list;

    D3D12_TEXTURE_BARRIER barriers[2 * max_color_attachments + 1];
    uint32 barrier_count = 0;
    for (uint32 index = 0; index < commands->color_count; ++index)
    {
        if (!commands->resolves[index]) continue;
        barriers[barrier_count++] = attachment_barrier(*commands->colors[index], D3D12_BARRIER_SYNC_RENDER_TARGET, D3D12_BARRIER_SYNC_RESOLVE,
            D3D12_BARRIER_ACCESS_RENDER_TARGET, D3D12_BARRIER_ACCESS_RESOLVE_SOURCE, D3D12_BARRIER_LAYOUT_RENDER_TARGET, D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE);
        barriers[barrier_count++] = attachment_barrier(*commands->resolves[index], D3D12_BARRIER_SYNC_DRAW, D3D12_BARRIER_SYNC_RESOLVE,
            D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_RESOLVE_DEST, commands->resolves[index]->texture->layout, D3D12_BARRIER_LAYOUT_RESOLVE_DEST);
    }
    record_texture_barriers(commands, barriers, barrier_count);

    // Finish in the attachment stages, resolves included. The caller's next barrier starts in the draw scope, which contains them.
    barrier_count = 0;
    for (uint32 index = 0; index < commands->color_count; ++index)
    {
        const RenderView& view = *commands->colors[index];
        const RenderView* resolve = commands->resolves[index];
        if (resolve)
        {
            list->ResolveSubresource(resolve->texture->resource, subresource(*resolve), view.texture->resource, subresource(view), resolve->format);
            barriers[barrier_count++] = attachment_barrier(*resolve, D3D12_BARRIER_SYNC_RESOLVE, D3D12_BARRIER_SYNC_RENDER_TARGET,
                D3D12_BARRIER_ACCESS_RESOLVE_DEST, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_LAYOUT_RESOLVE_DEST, resolve->texture->layout);
            barriers[barrier_count++] = attachment_barrier(view, D3D12_BARRIER_SYNC_RESOLVE, D3D12_BARRIER_SYNC_RENDER_TARGET,
                D3D12_BARRIER_ACCESS_RESOLVE_SOURCE, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE, view.texture->layout);
            continue;
        }
        const D3D12_DISCARD_REGION region{.FirstSubresource = subresource(view), .NumSubresources = 1};
        if (commands->discard_color[index]) list->DiscardResource(view.texture->resource, &region);
        barriers[barrier_count++] = attachment_barrier(view, D3D12_BARRIER_SYNC_RENDER_TARGET, D3D12_BARRIER_SYNC_RENDER_TARGET,
            D3D12_BARRIER_ACCESS_RENDER_TARGET, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_LAYOUT_RENDER_TARGET, view.texture->layout);
    }
    if (const RenderView* depth = commands->depth)
    {
        for (uint32 plane = 0; plane < 2; ++plane)
        {
            const D3D12_DISCARD_REGION region{.FirstSubresource = subresource(*depth, plane), .NumSubresources = 1};
            if (plane ? commands->discard_stencil : commands->discard_depth) list->DiscardResource(depth->texture->resource, &region);
        }
        barriers[barrier_count++] = attachment_barrier(*depth, D3D12_BARRIER_SYNC_DEPTH_STENCIL, D3D12_BARRIER_SYNC_DEPTH_STENCIL,
            D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, depth->texture->layout);
    }
    record_texture_barriers(commands, barriers, barrier_count);
}

void set_viewport(CommandBuffer* commands, const Viewport& viewport) noexcept
{
    assert(commands && (viewport.min_depth <= viewport.max_depth || commands->state->inverted_depth_range) && "this GPU has no inverted depth ranges");
    // Clip space has y down, as on Vulkan. D3D12 has it up, so invert the height.
    const D3D12_VIEWPORT flipped{
        .TopLeftX = viewport.x,
        .TopLeftY = viewport.y + viewport.height,
        .Width = viewport.width,
        .Height = -viewport.height,
        .MinDepth = viewport.min_depth,
        .MaxDepth = viewport.max_depth,
    };
    commands->list->RSSetViewports(1, &flipped);
}

void set_scissor(CommandBuffer* commands, const Scissor& scissor) noexcept
{
    assert(commands);
    const D3D12_RECT rect{
        .left = scissor.x,
        .top = scissor.y,
        .right = scissor.x + static_cast<int32>(scissor.width),
        .bottom = scissor.y + static_cast<int32>(scissor.height),
    };
    commands->list->RSSetScissorRects(1, &rect);
}

void set_depth_stencil(CommandBuffer* commands, const DepthStencilState& state) noexcept
{
    assert(commands);
    uint64 packed = 0;
    if (state.depth_test) packed |= 1 | uint64(state.depth_write) << 1 | uint64(state.depth_compare) << 2;
    if (state.stencil_test)
    {
        packed |= uint64{1} << 5 | uint64(state.stencil_read_mask) << 6 | uint64(state.stencil_write_mask) << 14;
        packed |= (uint64(state.front.compare) | uint64(state.front.fail) << 3 | uint64(state.front.pass) << 6 | uint64(state.front.depth_fail) << 9) << 22;
        packed |= (uint64(state.back.compare) | uint64(state.back.fail) << 3 | uint64(state.back.pass) << 6 | uint64(state.back.depth_fail) << 9) << 34;
        commands->list->OMSetFrontAndBackStencilRef(state.front.reference, state.back.reference);
    }
    commands->depth_stencil = packed;
    commands->pipeline_changed = true;
}

void bind_pso(CommandBuffer* commands, const PSO* pso) noexcept
{
    assert(commands && pso);
    commands->pso = pso;
    commands->pipeline_changed = true;
}

namespace
{

// Applies pending state before a draw or dispatch.
void prepare_work(CommandBuffer* commands, const void* root) noexcept
{
    const PSO* pso = commands->pso;
    assert(pso && reinterpret_cast<uintptr>(root) % commands->state->caps.root_alignment == 0);
    ID3D12GraphicsCommandList8* list = commands->list;
    flush_barriers(commands);
    if (commands->heaps_changed)
    {
        // Direct indexing uses the heaps that are bound when the root signature is set.
        list->SetDescriptorHeaps(2, commands->heaps);
        list->SetComputeRootSignature(commands->state->root_signature);
        list->SetGraphicsRootSignature(commands->state->root_signature);
        commands->heaps_changed = false;
    }
    if (commands->pipeline_changed)
    {
        const uint64 state = commands->depth_stencil & pso->depth_stencil_mask;
        PSOVariant* variant = static_cast<PSOVariant*>(ReadPointerAcquire(reinterpret_cast<void* const volatile*>(&pso->variants)));
        while (variant && variant->depth_stencil != state) variant = variant->next;
        if (!variant)
        {
            AcquireSRWLockExclusive(&pso->lock);
            variant = pso->variants;
            while (variant && variant->depth_stencil != state) variant = variant->next;
            if (!variant)
            {
                variant = new PSOVariant{.depth_stencil = state, .next = pso->variants};
                require_hr(commands->state, create_variant(pso, state, &variant->pipeline), "CreateGraphicsPipelineState (depth-stencil variant)");
                WritePointerRelease(reinterpret_cast<void* volatile*>(&pso->variants), variant);
            }
            ReleaseSRWLockExclusive(&pso->lock);
        }
        list->SetPipelineState(variant->pipeline);
        commands->pipeline_changed = false;
    }
    if (pso->compute) list->SetComputeRoot32BitConstants(0, 2, &root, 0);
    else list->SetGraphicsRoot32BitConstants(0, 2, &root, 0);
}

void bind_indices(CommandBuffer* commands, GpuRange indices, IndexType type) noexcept
{
    const uint64 address = reinterpret_cast<uintptr>(indices.gpu);
    const D3D12_INDEX_BUFFER_VIEW view{
        .BufferLocation = commands->state->windows[address / window_size].address + address % window_size,
        .SizeInBytes = static_cast<uint32>(indices.size),
        .Format = type == IndexType::uint16 ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT,
    };
    commands->list->IASetIndexBuffer(&view);
}

void execute_indirect(CommandBuffer* commands, ID3D12CommandSignature* signature, GpuRange arguments, uint32 count, uint32 size, uint32 stride) noexcept
{
    const uint64 address = reinterpret_cast<uintptr>(arguments.gpu);
    const Window& window = commands->state->windows[address / window_size];
    // The stride belongs to the signature. Record draws with another one separately.
    const uint32 batch = stride == 0 || stride == size ? count : 1;
    for (uint32 index = 0; index < count; index += batch)
        commands->list->ExecuteIndirect(signature, batch, window.buffer, window.offset + address % window_size + uint64(index) * stride, nullptr, 0);
}

} // namespace

void draw(CommandBuffer* commands, const void* root, uint32 vertex_count, uint32 instance_count, uint32 first_vertex, uint32 first_instance) noexcept
{
    prepare_work(commands, root);
    commands->list->DrawInstanced(vertex_count, instance_count, first_vertex, first_instance);
}

void draw_indexed(CommandBuffer* commands, const void* root, GpuRange indices, IndexType type, uint32 index_count, uint32 instance_count, uint32 first_index,
                  int32 vertex_offset, uint32 first_instance) noexcept
{
    prepare_work(commands, root);
    bind_indices(commands, indices, type);
    commands->list->DrawIndexedInstanced(index_count, instance_count, first_index, vertex_offset, first_instance);
}

void draw_indirect(CommandBuffer* commands, const void* root, GpuRange arguments, uint32 draw_count, uint32 stride) noexcept
{
    prepare_work(commands, root);
    execute_indirect(commands, commands->state->draw_signature, arguments, draw_count, sizeof(D3D12_DRAW_ARGUMENTS), stride);
}

void draw_indexed_indirect(CommandBuffer* commands, const void* root, GpuRange indices, IndexType type, GpuRange arguments, uint32 draw_count,
                           uint32 stride) noexcept
{
    prepare_work(commands, root);
    bind_indices(commands, indices, type);
    execute_indirect(commands, commands->state->draw_indexed_signature, arguments, draw_count, sizeof(D3D12_DRAW_INDEXED_ARGUMENTS), stride);
}

void dispatch(CommandBuffer* commands, const void* root, uint32x3 group_count) noexcept
{
    prepare_work(commands, root);
    commands->list->Dispatch(group_count.x, group_count.y, group_count.z);
}

void dispatch_indirect(CommandBuffer* commands, const void* root, GpuRange arguments) noexcept
{
    prepare_work(commands, root);
    execute_indirect(commands, commands->state->dispatch_signature, arguments, 1, sizeof(D3D12_DISPATCH_ARGUMENTS), 0);
}

// create_mesh_pso never returns a pipeline for these.
void draw_meshlets(CommandBuffer*, const void*, uint32x3) noexcept
{
    assert(false && "mesh shaders are unsupported");
}

void draw_meshlets_indirect(CommandBuffer*, const void*, GpuRange, uint32, uint32) noexcept
{
    assert(false && "mesh shaders are unsupported");
}

} // namespace gpu
