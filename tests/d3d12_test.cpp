// Checks bytes and pixels, and fails on any message of the debug layer. Arguments: another shader directory, then part of a device name.
#include "d3d12_shared.h"
#include "shader_code.h"
#include <string.h>
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

using namespace gpu;

namespace
{

constexpr uint32 extent = 64;
constexpr uint64 upload_size = 1 << 20;

int checks = 0;
int failures = 0;
int messages = 0;
int spurious = 0;
const char* shader_directory = NOGRAPHICSAPI_D3D12_SHADERS;

void on_message(const char* message, bool fatal) noexcept
{
    // GPU-based validation on WARP sometimes calls a texture uninitialized that a completed submission has initialized. Plain D3D12
    // programs get the same reports. A texture that is really uninitialized is reported at every use.
    if (strstr(message, "GPU-BASED VALIDATION") && strstr(message, "Layout: D3D12_BARRIER_LAYOUT_UNDEFINED"))
    {
        ++spurious;
        return;
    }
    ++messages;
    printf("%s: %s\n", fatal ? "fatal" : "message", message);
}

bool check(bool passed, const char* name)
{
    ++checks;
    if (!passed)
    {
        ++failures;
        printf("FAILED: %s\n", name);
    }
    return passed;
}

// The next call must fail and say why.
void check_failure(bool failed, const char* name)
{
    check(failed && messages > 0, name);
    messages = 0;
}

struct Test
{
    Device* device = nullptr;
    TimelineSemaphore* timeline = nullptr;
    uint64 submitted = 0;
    CommandPool* pool = nullptr;
    GpuHeap upload{};
    GpuHeap readback{};
    GpuHeap storage{};
    uint64 used = 0; // Bytes of upload.
    TextureDescriptorHeap* textures = nullptr;
    SamplerDescriptorHeap* samplers = nullptr;
    TextureHeap memory{};
    uint64 placed = 0;
    Texture* target = nullptr;
    RenderView* target_view = nullptr;
};

template<typename T>
T* upload(Test& test, const T* data, size_t count = 1)
{
    const uint64 offset = (test.used + 15) & ~uint64{15};
    test.used = offset + sizeof(T) * count;
    memcpy(test.upload.range.cpu + offset, data, sizeof(T) * count);
    return reinterpret_cast<T*>(test.upload.range.gpu + offset);
}

ShaderStage shader(const char* name)
{
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s.dxil", shader_directory, name);
    const Span<byte> code = read_shader(path); // Kept until exit.
    if (!code.data) exit(1);
    return {.code = {code.data, code.size}};
}

D3D12TestRoot make_root(const void* input)
{
    return {.input = input, .output = nullptr, .tint = {1, 1, 1, 1}, .scale = {1, 1}, .offset = {0, 0}, .depth = 0.5f, .count = 0, .image = 0,
            .image_sampler = 0};
}

Texture* place(Test& test, const TextureDesc& desc)
{
    const SizeAlign requirement = get_texture_size_align(test.device, desc);
    if (!requirement.size) return nullptr;
    const uint64 offset = (test.placed + requirement.align - 1) / requirement.align * requirement.align;
    test.placed = offset + requirement.size;
    if (test.placed > test.memory.size) return nullptr;
    return create_texture(test.device, desc, test.memory, offset);
}

CommandBuffer* begin(Test& test)
{
    reset_command_pool(test.pool);
    CommandBuffer* commands = begin_commands(test.pool);
    set_texture_descriptor_heap(commands, test.textures);
    set_sampler_descriptor_heap(commands, test.samplers);
    return commands;
}

void finish(Test& test, CommandBuffer* commands)
{
    barrier(commands, Stage::transfer, Access::transfer_write, Stage::host, Access::host_read);
    end_commands(commands);
    submit(test.device, {.commands = {commands}, .completion = {test.timeline, ++test.submitted}});
    wait_timeline({test.timeline, test.submitted});
    test.used = 0;
}

void begin_target(Test& test, CommandBuffer* commands, LoadOp load = LoadOp::clear)
{
    begin_render_pass(commands, {.colors = {{.render_view = test.target_view, .load = load, .clear = {0, 0, 0, 0}}}});
}

// Copies the target to readback memory, where pixel() finds it.
void end_target(Test& test, CommandBuffer* commands)
{
    end_render_pass(commands);
    barrier(commands, Stage::color_output, Access::color_write, Stage::transfer, Access::transfer_read);
    copy_texture_to_memory(commands, test.target, gpu_range(test.readback));
    finish(test, commands);
}

uint32 pixel(const Test& test, uint32 x, uint32 y)
{
    uint32 value;
    memcpy(&value, test.readback.range.cpu + 4 * (y * extent + x), 4);
    return value;
}

uint32 covered(const Test& test, uint32 value = 0xffffffff)
{
    uint32 count = 0;
    for (uint32 i = 0; i < extent * extent; ++i) count += pixel(test, i % extent, i / extent) == value;
    return count;
}

// Keeps the GPU busy with small submissions for about the given time.
struct Load
{
    const PSO* chain = nullptr;
    GpuHeap heap{};
    CommandPool* pool = nullptr;
    uint32 dispatches = 1; // For 20 ms.
};

uint64 occupy(Test& test, Load& load, uint32 milliseconds)
{
    reset_command_pool(load.pool);
    for (uint32 time = 0; time < milliseconds; time += 20)
    {
        CommandBuffer* commands = begin_commands(load.pool);
        bind_pso(commands, load.chain);
        for (uint32 i = 0; i < load.dispatches; ++i)
        {
            dispatch(commands, load.heap.range.gpu, {1024, 1, 1});
            barrier(commands, Stage::compute, Access::shader_write, Stage::compute, Access::shader_read | Access::shader_write);
        }
        end_commands(commands);
        submit(test.device, {.commands = {commands}, .completion = {test.timeline, ++test.submitted}});
    }
    return test.submitted;
}

Load create_load(Test& test, const PSO* chain)
{
    constexpr uint32 count = 1024;
    Load load{.chain = chain, .heap = create_gpu_heap(test.device, 65536), .pool = create_command_pool(test.device)};
    D3D12TestRoot root = make_root(load.heap.range.gpu + 1024);
    root.output = load.heap.range.gpu + 32768;
    root.count = count;
    memcpy(load.heap.range.cpu, &root, sizeof(root));
    const void* const values = load.heap.range.gpu + 16384;
    for (uint32 i = 0; i < count; ++i) memcpy(load.heap.range.cpu + 1024 + 8 * i, &values, 8);
    for (uint32 i = 0; i < 2; ++i) // The first run compiles.
    {
        const ULONGLONG start = GetTickCount64();
        wait_timeline({test.timeline, occupy(test, load, 200)});
        const uint32 time = static_cast<uint32>(GetTickCount64() - start);
        if (i) load.dispatches = load.dispatches * 200 / (time ? time : 1) + 1;
        else load.dispatches = time < 100 ? 16 : 1;
    }
    return load;
}

struct ThreadWork
{
    const PSO* pso;
    const D3D12TestRoot* root;
    CommandPool* pool;
    CommandBuffer* commands;
    RenderView* color;
    RenderView* depth;
};

struct HeapWork
{
    Device* device;
    GpuHeap heaps[8];
};

// Each thread keeps eight heaps and replaces them in turn. The values tell whose the memory is.
DWORD WINAPI heap_thread(void* data)
{
    HeapWork& work = *static_cast<HeapWork*>(data);
    for (uint32 i = 0; i < 64; ++i)
    {
        GpuHeap& heap = work.heaps[i % 8];
        destroy_gpu_heap(heap);
        heap = create_gpu_heap(work.device, 4096 + 65536 * (i % 5));
        if (!heap.owner) return 1;
        const uint32 value = static_cast<uint32>(reinterpret_cast<uintptr>(heap.range.gpu) >> 16);
        for (uint32 word = 0; word < 16; ++word) memcpy(heap.range.cpu + heap.range.size - 64 + 4 * word, &value, 4);
    }
    return 0;
}

DWORD WINAPI record_thread(void* data)
{
    const ThreadWork& work = *static_cast<ThreadWork*>(data);
    begin_render_pass(work.commands, {.colors = {{.render_view = work.color, .load = LoadOp::clear, .clear = {0, 0, 0, 0}}},
                                      .depth = {.render_view = work.depth, .load = LoadOp::clear, .clear = 0.5f}});
    bind_pso(work.commands, work.pso);
    // Every thread needs the same 16 variants at the same time.
    for (uint32 state = 0; state < 16; ++state)
    {
        set_depth_stencil(work.commands, {.depth_test = true, .depth_write = state >= 8, .depth_compare = static_cast<CompareOp>(state % 8)});
        draw(work.commands, work.root, 3);
    }
    end_render_pass(work.commands);
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc > 1) shader_directory = argv[1];
    setvbuf(stdout, nullptr, _IONBF, 0); // Keep messages that precede an abort.
    set_error_callback(on_message);
    Test test;
    Device*& device = test.device;

    // Adapter selection. An explicit choice fails instead of falling back.
    check_failure(create_device({.device_index = 1000}).error == Error::unsupported, "device index out of range");
    check_failure(create_device({.device_name = {"no such adapter", 15}}).error == Error::unsupported, "unknown device name");
    check_failure(create_device({.desired_compute_queue_count = 1}).error == Error::unsupported, "compute queue");
    const char* requested = argc > 2 ? argv[2] : "";
    const DeviceInit initialized = create_device({.device_name = {requested, strlen(requested)}});
    if (initialized.error == Error::unsupported) return 77;
    device = initialized.device;
    if (!check(device != nullptr, "default device")) return 1;
    const DeviceCaps caps = get_device_caps(device);
    char name[256];
    strncpy_s(name, caps.device_name, _TRUNCATE);
    destroy_device(device);
    device = create_device({.device_index = 0}).device;
    if (!check(device != nullptr, "device by index")) return 1;
    destroy_device(device);
    device = create_device({.timestamp_query_count = 8, .device_name = {name + 1, strlen(name) - 1}}).device;
    if (!check(device && !strcmp(get_device_caps(device).device_name, name), "device by name")) return 1;
    printf("%s, texture alignment %llu, %.1f ns per tick\n", name, caps.texture_heap_alignment, caps.timestamp_period_ns);
    check(caps.backend == Backend::d3d12 && caps.queue_count == 1 && caps.root_alignment == 16 && caps.timestamp_period_ns > 0 &&
          caps.fragment_queries, "caps");
    check(get_drawable_extent(device).x == 0 && set_swapchain_vsync(device, true) == Error::unsupported, "no swapchain without a window");
    check(supports_texture_format(device, Format::rgba8_unorm, TextureUsage::sampled | TextureUsage::storage | TextureUsage::color_attachment |
        TextureUsage::transfer_source),
          "rgba8 usages");
    check(!supports_texture_format(device, Format::d32_float, TextureUsage::color_attachment) &&
          supports_texture_format(device, Format::d32_float_s8_uint, TextureUsage::sampled | TextureUsage::depth_stencil_attachment) &&
          !supports_texture_format(device, Format::d32_float_s8_uint, TextureUsage::transfer_source), "depth usages");
    for (Format format : {Format::r8_srgb, Format::rg8_srgb, Format::r5g5b5a1_unorm, Format::bgra8_uint, Format::s8_uint, Format::eac_rg,
        Format::astc_4x4_unorm})
        check(!supports_texture_format(device, format, TextureUsage::sampled), "format without a DXGI equivalent");

    // The descriptor heap precedes every GPU heap, which must still appear in its buffer prefix.
    test.textures = create_texture_descriptor_heap(device, 64);
    test.samplers = create_sampler_descriptor_heap(device, 4);
    write_sampler_descriptor(test.samplers, 0, {.min_filter = Filter::nearest, .mag_filter = Filter::nearest, .mip_filter = Filter::nearest});
    write_sampler_descriptor(test.samplers, 2, {.address_u = AddressMode::clamp_to_edge, .anisotropic = true, .compare_enabled = true});
    copy_sampler_descriptors(test.samplers, 0, test.samplers, 1, 2);
    test.timeline = create_timeline_semaphore(device, 5);
    check(timeline_completed_value(test.timeline) == 5, "initial timeline value");
    test.submitted = 5;
    test.pool = create_command_pool(device);
    test.upload = create_gpu_heap(device, upload_size);
    test.readback = create_gpu_heap(device, upload_size, MemoryType::readback);
    test.storage = create_gpu_heap(device, upload_size, MemoryType::gpu_only);
    check(test.upload.range.cpu && test.readback.range.cpu && !test.storage.range.cpu, "mapped heaps");
    const bool warp = !strcmp(name, "Microsoft Basic Render Driver");
    test.memory = create_texture_heap(device, 48 << 20);
    const uint32* read = reinterpret_cast<const uint32*>(test.readback.range.cpu);

    test.target = place(test, {.extent = {extent, extent, 1}, .usage = TextureUsage::color_attachment | TextureUsage::transfer_source | TextureUsage::sampled});
    test.target_view = create_render_view(test.target);
    Texture* depth = place(test, {.extent = {extent, extent, 1}, .format = Format::d32_float, .usage = TextureUsage::depth_stencil_attachment |
        TextureUsage::sampled});
    RenderView* depth_view = create_render_view(depth);
    CommandBuffer* commands = begin(test);
    initialize_texture(commands, test.target);
    initialize_texture(commands, depth);
    finish(test, commands);

    const ColorTargetDesc color{.format = Format::rgba8_unorm};
    const ShaderStage vertex = shader("vertex"), vertex_base = shader("vertex_base"), tint = shader("tint"), sampled = shader("sampled");
    PSO* chain = create_compute_pso(device, shader("chain"));
    PSO* solid = create_graphics_pso(device, {.vertex = vertex, .fragment = tint, .color_targets = {color}});
    PSO* textured = create_graphics_pso(device, {.vertex = vertex, .fragment = sampled, .color_targets = {color}});
    PSO* based = create_graphics_pso(device, {.vertex = vertex_base, .fragment = tint, .color_targets = {color}});
    if (!check(chain && solid && textured && based, "pipelines")) return 1;

    // corner covers a quarter of clip space's negative quadrant, screen all of it. Clockwise when y points down.
    const float corner[]{-1, -1, 0, -1, -1, 0}, screen[]{-1, -1, 3, -1, -1, 3};
    // The diagonal passes through pixel centers. Those belong to the triangle on its right.
    constexpr uint32 corner_pixels = 31 * 32 / 2, opposite_pixels = 33 * 32 / 2;

    { // Copies with offsets, also within one heap.
        uint32 data[1024];
        for (uint32 i = 0; i < 1024; ++i) data[i] = i * 2654435761u;
        commands = begin(test);
        const uint32* source = upload(test, data, 1024);
        copy_memory(commands, {const_cast<uint32*>(source), 4096}, {test.storage.range.gpu + 20, 4096});
        barrier(commands, Stage::transfer, Access::transfer_write, Stage::transfer, Access::transfer_read | Access::transfer_write);
        copy_memory(commands, {test.storage.range.gpu + 24, 4092}, {test.storage.range.gpu + 8192, 4092});
        barrier(commands, Stage::none, Access::none, Stage::color_output, Access::none);
        barrier(commands, Stage::all_commands | Stage::host, Access::transfer_write, Stage::transfer, Access::transfer_read);
        copy_memory(commands, {test.storage.range.gpu + 8192, 4092}, {test.readback.range.gpu + 12, 4092});
        finish(test, commands);
        check(!memcmp(read + 3, data + 1, 4092), "upload, copy, readback");
    }

    // Pointers through a table to two later heaps and null, then the same with a heap that reuses a number.
    GpuHeap first = create_gpu_heap(device, 256, MemoryType::gpu_only);
    GpuHeap second = create_gpu_heap(device, 100);
    for (uint32 round = 0; round < 2; ++round)
    {
        uint32 values[16];
        for (uint32 i = 0; i < 16; ++i)
        {
            values[i] = 1000 * (round + 1) + i;
            memcpy(second.range.cpu + 4 * i, &i, 4);
        }
        commands = begin(test);
        copy_memory(commands, {upload(test, values, 16), 64}, {first.range.gpu + 64, 64});
        barrier(commands, Stage::transfer, Access::transfer_write, Stage::compute, Access::shader_read);
        const void* table[]{first.range.gpu + 64, second.range.gpu, nullptr, first.range.gpu + 64};
        D3D12TestRoot root = make_root(upload(test, table, 4));
        root.output = test.storage.range.gpu + 512;
        root.count = 4;
        bind_pso(commands, chain);
        dispatch(commands, upload(test, &root), {16, 1, 1});
        barrier(commands, Stage::compute, Access::shader_write, Stage::transfer, Access::transfer_read);
        copy_memory(commands, {test.storage.range.gpu + 512, 64}, gpu_range(test.readback));
        finish(test, commands);
        bool correct = true;
        for (uint32 i = 0; i < 16; ++i) correct &= read[i] == 2 * values[i] + i;
        check(correct, round ? "pointers into a reused window" : "pointers through two buffers");
        const void* address = first.range.gpu;
        destroy_gpu_heap(first);
        first = create_gpu_heap(device, 512, MemoryType::gpu_only);
        check(first.range.gpu == address, "address reuse");
    }

    { // Shaders and copies write CPU-visible and readback memory.
        uint32 values[16];
        for (uint32 i = 0; i < 16; ++i) values[i] = 77 * i + 5;
        const uint32 zeros[16]{};
        commands = begin(test);
        uint32* source = upload(test, values, 16);
        uint32* copied = upload(test, zeros, 16);
        uint32* written = upload(test, zeros, 16);
        const void* table[]{source, copied, written};
        D3D12TestRoot root = make_root(upload(test, table, 3));
        copy_memory(commands, {source, 64}, {copied, 64});
        barrier(commands, Stage::transfer, Access::transfer_write, Stage::compute, Access::shader_read);
        bind_pso(commands, chain);
        root.output = written; // The source twice.
        root.count = 2;
        dispatch(commands, upload(test, &root), {16, 1, 1});
        barrier(commands, Stage::compute, Access::shader_write, Stage::compute, Access::shader_read);
        root.output = test.readback.range.gpu; // All three.
        root.count = 3;
        dispatch(commands, upload(test, &root), {16, 1, 1});
        barrier(commands, Stage::compute, Access::shader_write, Stage::host, Access::host_read);
        finish(test, commands);
        bool correct = true;
        for (uint32 i = 0; i < 16; ++i) correct &= read[i] == 4 * values[i];
        check(correct, "writes to CPU-visible and readback memory");
    }

    // Both ends of the largest heap. Views and heaps only 1 MiB larger fail, on WARP already at 2 GiB.
    const uint64 largest = (uint64{warp ? 2u : 4u} << 30) - (1 << 20);
    for (MemoryType memory : {MemoryType::cpu_visible, MemoryType::gpu_only, MemoryType::readback, MemoryType::gpu_upload})
    {
        const GpuHeap heap = create_gpu_heap(device, largest, memory);
        if (!check(heap.owner != nullptr, "largest heap")) continue;
        uint32 values[16];
        for (uint32 i = 0; i < 16; ++i) values[i] = 3000 * static_cast<uint32>(memory) + i;
        commands = begin(test);
        const void* table[]{upload(test, values, 16), heap.range.gpu, heap.range.gpu + largest - 64};
        const uint32 zeros[16]{};
        copy_memory(commands, {upload(test, zeros, 16), 64}, {heap.range.gpu, 64});
        copy_memory(commands, {upload(test, zeros, 16), 64}, {heap.range.gpu + largest - 64, 64});
        barrier(commands, Stage::transfer, Access::transfer_write, Stage::compute, Access::shader_read | Access::shader_write);
        bind_pso(commands, chain);
        D3D12TestRoot root = make_root(upload(test, table, 3));
        for (uint32 count = 1; count < 4; ++count)
        {
            // The first word, then the last ones, then everything: 1, 2 and 4 times the values.
            root.output = count == 1 ? heap.range.gpu : count == 2 ? heap.range.gpu + largest - 64 : test.storage.range.gpu;
            root.count = count;
            dispatch(commands, upload(test, &root), {16, 1, 1});
            barrier(commands, Stage::compute, Access::shader_write, Stage::compute | Stage::transfer, Access::shader_read | Access::transfer_read);
        }
        copy_memory(commands, {test.storage.range.gpu, 64}, {test.readback.range.gpu, 64});
        copy_memory(commands, {heap.range.gpu + largest - 64, 64}, {test.readback.range.gpu + 64, 64});
        finish(test, commands);
        bool correct = true;
        for (uint32 i = 0; i < 16; ++i) correct &= read[i] == 4 * values[i] && read[16 + i] == 2 * values[i];
        check(correct, "both ends of the largest heap");
        destroy_gpu_heap(heap);
    }

    { // The CPU writes a heap that may be video memory, and a shader reads it and writes back.
        const GpuHeap heap = create_gpu_heap(device, 65536, MemoryType::gpu_upload);
        if (!check(heap.range.cpu != nullptr, "mapped GPU upload heap")) return 1;
        uint32 values[16];
        for (uint32 i = 0; i < 16; ++i) values[i] = 13 * i + 1;
        memcpy(heap.range.cpu + 256, values, 64);
        const void* table[]{heap.range.gpu + 256};
        memcpy(heap.range.cpu + 512, table, sizeof(table));
        D3D12TestRoot root = make_root(heap.range.gpu + 512);
        root.output = heap.range.gpu + 1024;
        root.count = 1;
        memcpy(heap.range.cpu, &root, sizeof(root));
        commands = begin(test);
        bind_pso(commands, chain);
        dispatch(commands, heap.range.gpu, {16, 1, 1});
        barrier(commands, Stage::compute, Access::shader_write, Stage::transfer, Access::transfer_read);
        copy_memory(commands, {heap.range.gpu + 1024, 64}, {test.readback.range.gpu, 64});
        finish(test, commands);
        check(!memcmp(read, values, 64), caps.gpu_upload ? "GPU upload heap" : "GPU upload heap in system memory");
        printf("GPU upload heaps: %s\n", caps.gpu_upload ? "yes" : "no");
        destroy_gpu_heap(heap);
    }

    { // Memory of a destroyed heap is gone: reads return zero and writes are dropped.
        const GpuHeap heap = create_gpu_heap(device, 65536, MemoryType::gpu_only);
        uint32 values[16];
        for (uint32 i = 0; i < 16; ++i) values[i] = i + 1;
        commands = begin(test);
        copy_memory(commands, {upload(test, values, 16), 64}, {heap.range.gpu, 64});
        finish(test, commands);
        destroy_gpu_heap(heap);
        commands = begin(test);
        const void* table[]{upload(test, values, 16), heap.range.gpu};
        D3D12TestRoot root = make_root(upload(test, table, 2));
        bind_pso(commands, chain);
        root.output = heap.range.gpu;
        root.count = 1;
        dispatch(commands, upload(test, &root), {16, 1, 1});
        barrier(commands, Stage::compute, Access::shader_write, Stage::compute, Access::shader_read);
        root.output = test.readback.range.gpu;
        root.count = 2;
        dispatch(commands, upload(test, &root), {16, 1, 1});
        finish(test, commands);
        check(!memcmp(read, values, 64), "address of a destroyed heap");
    }

    if (!warp)
    { // A heap in two windows. Shaders cannot reach the last MiB of the first one, commands can.
        const GpuHeap heap = create_gpu_heap(device, uint64{5} << 30, MemoryType::gpu_only);
        if (!check(heap.owner && !(reinterpret_cast<uintptr>(heap.range.gpu) & 0xffffffff), "heap over 4 GiB")) return 1;
        byte* boundary = heap.range.gpu + (uint64{4} << 30);
        byte* const places[]{heap.range.gpu, boundary - (1 << 20) - 64, boundary, heap.range.gpu + heap.range.size - 64};
        uint32 values[32];
        for (uint32 i = 0; i < 32; ++i) values[i] = 100 * i + 9;
        commands = begin(test);
        const uint32* source = upload(test, values, 32);
        bind_pso(commands, chain);
        for (byte* place : places)
        {
            // Shaders store the values there and add up all places.
            const void* table[]{source};
            D3D12TestRoot root = make_root(upload(test, table));
            root.output = place;
            root.count = 1;
            dispatch(commands, upload(test, &root), {16, 1, 1});
        }
        barrier(commands, Stage::compute, Access::shader_write, Stage::compute, Access::shader_read);
        D3D12TestRoot sum = make_root(upload(test, places, 4));
        sum.output = test.readback.range.gpu;
        sum.count = 4;
        dispatch(commands, upload(test, &sum), {16, 1, 1});
        barrier(commands, Stage::compute, Access::shader_write, Stage::transfer, Access::transfer_read | Access::transfer_write);
        copy_memory(commands, {const_cast<uint32*>(source), 128}, {boundary - 64, 128}); // Across the boundary.
        barrier(commands, Stage::transfer, Access::transfer_write, Stage::transfer, Access::transfer_read);
        copy_memory(commands, {boundary - 64, 128}, {test.readback.range.gpu + 256, 128});
        finish(test, commands);
        bool correct = true;
        for (uint32 i = 0; i < 16; ++i) correct &= read[i] == 4 * values[i];
        check(correct, "shaders in both windows of a heap");
        check(!memcmp(read + 64, values, 128), "copy across windows");

        // Shaders see zeros in the last MiB and do not change it. Their address arithmetic carries into the second window.
        PSO* walk = create_compute_pso(device, shader("walk"));
        commands = begin(test);
        source = upload(test, values, 32);
        for (uint32 i = 1; i < 5; ++i) copy_memory(commands, {const_cast<uint32*>(source) + i, 4}, {heap.range.gpu + (uint64{i} << 30) + 16, 4});
        barrier(commands, Stage::transfer, Access::transfer_write, Stage::compute, Access::shader_read | Access::shader_write);
        bind_pso(commands, walk);
        D3D12TestRoot steps = make_root(heap.range.gpu + (uint64{1} << 30) + 16);
        steps.output = test.readback.range.gpu;
        dispatch(commands, upload(test, &steps), {4, 1, 1});
        bind_pso(commands, chain);
        const void* const tail[]{boundary - 64};
        D3D12TestRoot hidden = make_root(upload(test, tail));
        hidden.output = test.readback.range.gpu + 256;
        hidden.count = 1;
        dispatch(commands, upload(test, &hidden), {16, 1, 1});
        const void* const other[]{source + 16};
        D3D12TestRoot dropped = make_root(upload(test, other));
        dropped.output = boundary - 64;
        dropped.count = 1;
        dispatch(commands, upload(test, &dropped), {16, 1, 1});
        barrier(commands, Stage::compute, Access::shader_write, Stage::transfer, Access::transfer_read);
        copy_memory(commands, {boundary - 64, 64}, {test.readback.range.gpu + 512, 64});
        finish(test, commands);
        const uint32 zeros[16]{};
        check(!memcmp(read, values + 1, 16), "address arithmetic across windows");
        check(!memcmp(read + 64, zeros, 64) && !memcmp(read + 128, values, 64), "last MiB of a window");
        destroy_pso(walk);

        // Vertices, indices, indirect arguments, a root and a texture in the second window.
        commands = begin(test);
        const uint32 indices[]{0, 1, 2}, draw_arguments[]{3, 1, 0, 0, 0};
        D3D12TestRoot root = make_root(boundary + 256);
        copy_memory(commands, {upload(test, corner, 6), 24}, {boundary + 256, 24});
        copy_memory(commands, {upload(test, &root), sizeof(root)}, {boundary + 512, sizeof(root)});
        copy_memory(commands, {upload(test, indices, 3), 12}, {boundary + 1024, 12});
        copy_memory(commands, {upload(test, draw_arguments, 5), 20}, {boundary + 2048, 20});
        barrier(commands, Stage::transfer, Access::transfer_write, Stage::indirect | Stage::index_input | Stage::vertex | Stage::fragment,
                Access::indirect_read | Access::index_read | Access::shader_read);
        begin_target(test, commands);
        bind_pso(commands, solid);
        draw_indexed_indirect(commands, reinterpret_cast<D3D12TestRoot*>(boundary + 512), {boundary + 1024, 12}, IndexType::uint32, {boundary + 2048, 20});
        end_render_pass(commands);
        barrier(commands, Stage::color_output, Access::color_write, Stage::transfer, Access::transfer_read);
        copy_texture_to_memory(commands, test.target, {boundary + 65536, 16384});
        barrier(commands, Stage::transfer, Access::transfer_write, Stage::transfer, Access::transfer_read);
        copy_memory(commands, {boundary + 65536, 16384}, {test.readback.range.gpu, 16384});
        finish(test, commands);
        check(covered(test) == corner_pixels, "draw from the second window");

        const GpuHeap neighbor = create_gpu_heap(device, 65536);
        check(reinterpret_cast<uintptr>(neighbor.range.gpu) == reinterpret_cast<uintptr>(boundary) + (uint64{4} << 30), "window after a large heap");
        destroy_gpu_heap(neighbor);
        destroy_gpu_heap(heap);
    }

    // An overrun does not reach the next heap, also if the size is a multiple of 4 GiB or almost one.
    for (uint64 size : {uint64{65536}, uint64{4} << 30, (uint64{4} << 30) - 16})
    {
        if (warp && size > largest) continue;
        const GpuHeap low = create_gpu_heap(device, size, MemoryType::gpu_only), high = create_gpu_heap(device, 65536, MemoryType::gpu_only);
        if (!check(low.owner && high.owner, "neighboring heaps")) return 1;
        const uint64 windows = (reinterpret_cast<uintptr>(high.range.gpu) - reinterpret_cast<uintptr>(low.range.gpu)) >> 32;
        check(windows == (size > largest ? 2 : 1), "windows of a heap");
        uint32 values[16];
        for (uint32 i = 0; i < 16; ++i) values[i] = i + 40;
        const uint32 zeros[2048]{};
        commands = begin(test);
        const void* table[]{upload(test, values, 16)};
        copy_memory(commands, {upload(test, zeros, 2048), 8192}, {high.range.gpu, 8192});
        barrier(commands, Stage::transfer, Access::transfer_write, Stage::compute, Access::shader_write);
        D3D12TestRoot root = make_root(upload(test, table));
        root.count = 1;
        bind_pso(commands, chain);
        for (uint64 excess : {0, 4096})
        {
            root.output = low.range.gpu + size + excess;
            dispatch(commands, upload(test, &root), {16, 1, 1});
        }
        barrier(commands, Stage::compute, Access::shader_write, Stage::transfer, Access::transfer_read);
        copy_memory(commands, {high.range.gpu, 8192}, {test.readback.range.gpu, 8192});
        finish(test, commands);
        check(!memcmp(read, zeros, 8192), "overrun between heaps");
        destroy_gpu_heap(low);
        destroy_gpu_heap(high);
    }

    // GPU-based validation waits for each submission, so nothing overlaps.
    char validation[8]{};
    GetEnvironmentVariableA("NGA_D3D12_DEBUG", validation, sizeof(validation));
    const bool overlap = strcmp(validation, "2");
    Load load = create_load(test, chain);
    { // Nothing waits for a busy GPU, and all heaps work.
        static GpuHeap many[300];
        const uint64 busy = occupy(test, load, 1500);
        for (uint32 i = 0; i < 200; ++i) many[i] = create_gpu_heap(device, 65536 + 65536 * (i % 3), i % 2 ? MemoryType::gpu_only : MemoryType::cpu_visible);
        for (uint32 i = 0; i < 100; ++i) destroy_gpu_heap(many[i]);
        for (uint32 i = 200; i < 300; ++i) many[i] = create_gpu_heap(device, 65536, MemoryType::gpu_only);
        const GpuHeap large = create_gpu_heap(device, 64 << 20, MemoryType::gpu_only);
        const TextureHeap large_textures = create_texture_heap(device, 64 << 20);
        TextureDescriptorHeap* descriptors = create_texture_descriptor_heap(device, 16);
        commands = begin(test);
        const uint32 values[16]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
        for (uint32 i = 100; i < 300; ++i)
        {
            // Every heap stores the values and its number.
            uint32 marked[16];
            for (uint32 word = 0; word < 16; ++word) marked[word] = values[word] + 100 * i;
            copy_memory(commands, {upload(test, marked, 16), 64}, {many[i].range.gpu + many[i].range.size - 64, 64});
        }
        barrier(commands, Stage::transfer, Access::transfer_write, Stage::compute | Stage::transfer, Access::shader_read | Access::transfer_read);
        const void* table[200];
        for (uint32 i = 0; i < 200; ++i) table[i] = many[100 + i].range.gpu + many[100 + i].range.size - 64;
        D3D12TestRoot root = make_root(upload(test, table, 200));
        root.output = test.readback.range.gpu;
        root.count = 200;
        bind_pso(commands, chain);
        dispatch(commands, upload(test, &root), {16, 1, 1});
        for (uint32 i = 0; i < 200; ++i)
            copy_memory(commands, {many[100 + i].range.gpu + many[100 + i].range.size - 64, 64}, {test.readback.range.gpu + 64 + 64 * i, 64});
        barrier(commands, Stage::compute | Stage::transfer, Access::shader_write | Access::transfer_write, Stage::host, Access::host_read);
        end_commands(commands);
        submit(device, {.commands = {commands}, .completion = {test.timeline, ++test.submitted}});
        check(!overlap || timeline_completed_value(test.timeline) < busy, "no call waits for a busy GPU");
        wait_timeline({test.timeline, test.submitted});
        test.used = 0;
        bool correct = large.owner && large_textures.owner && descriptors;
        for (uint32 word = 0; word < 16; ++word)
        {
            correct &= read[word] == 200 * values[word] + 100 * (100 + 299) * 100;
            for (uint32 i = 0; i < 200; ++i) correct &= read[16 + 16 * i + word] == values[word] + 100 * (100 + i);
        }
        check(correct, "heaps created while the GPU is busy");
        for (uint32 i = 100; i < 300; ++i) destroy_gpu_heap(many[i]);
        destroy_gpu_heap(large);
        destroy_texture_heap(large_textures);
        destroy_texture_descriptor_heap(descriptors);
    }

    { // Heaps take over the addresses of others while the GPU works on neither.
        CommandPool* pools[16];
        bool reused = true, in_flight = true;
        void* address = nullptr;
        for (uint32 round = 0; round < 16; ++round)
        {
            const GpuHeap heap = create_gpu_heap(device, 65536 * (1 + round % 2), MemoryType::gpu_only);
            reused &= !round || heap.range.gpu == address;
            address = heap.range.gpu;
            pools[round] = create_command_pool(device);
            commands = begin_commands(pools[round]);
            uint32 values[16];
            for (uint32 i = 0; i < 16; ++i) values[i] = 1000 * round + i;
            const void* table[]{upload(test, values, 16)};
            const void* second[]{heap.range.gpu + 256};
            D3D12TestRoot root = make_root(upload(test, table));
            root.output = heap.range.gpu + 256;
            root.count = 1;
            bind_pso(commands, chain);
            dispatch(commands, upload(test, &root), {16, 1, 1});
            barrier(commands, Stage::compute, Access::shader_write, Stage::compute, Access::shader_read);
            root = make_root(upload(test, second));
            root.output = test.readback.range.gpu + 64 * round;
            root.count = 1;
            dispatch(commands, upload(test, &root), {16, 1, 1});
            barrier(commands, Stage::compute, Access::shader_write, Stage::host, Access::host_read);
            end_commands(commands);
            submit(device, {.commands = {commands}, .completion = {test.timeline, ++test.submitted}});
            const uint64 last_use = test.submitted;
            const uint64 busy = occupy(test, load, 100);
            wait_timeline({test.timeline, last_use});
            destroy_gpu_heap(heap);
            in_flight &= timeline_completed_value(test.timeline) < busy;
            const GpuHeap next = create_gpu_heap(device, 65536, MemoryType::gpu_only);
            reused &= next.range.gpu == address;
            destroy_gpu_heap(next);
            wait_timeline({test.timeline, busy}); // The next load reuses its command buffers.
        }
        test.used = 0;
        bool correct = true;
        for (uint32 i = 0; i < 16 * 16; ++i) correct &= read[i] == 1000 * (i / 16) + i % 16;
        check(correct && (in_flight || !overlap), "address reuse with work in flight");
        check(reused, "addresses are free at once");
        for (CommandPool* pool : pools) destroy_command_pool(pool);
    }

    { // Threads replace heaps while the GPU is busy.
        HeapWork work[4]{};
        HANDLE threads[4];
        const uint64 busy = occupy(test, load, 1500);
        for (uint32 i = 0; i < 4; ++i)
        {
            work[i].device = device;
            threads[i] = CreateThread(nullptr, 0, heap_thread, &work[i], 0, nullptr);
        }
        WaitForMultipleObjects(4, threads, TRUE, INFINITE);
        check(!overlap || timeline_completed_value(test.timeline) < busy, "no thread waits for a busy GPU");
        wait_timeline({test.timeline, busy});
        bool correct = true;
        const void* table[32];
        uint32 expected = 0;
        for (uint32 i = 0; i < 4; ++i)
        {
            DWORD exit_code = 1;
            GetExitCodeThread(threads[i], &exit_code);
            CloseHandle(threads[i]);
            correct &= exit_code == 0;
            for (uint32 slot = 0; slot < 8; ++slot)
            {
                const GpuCpuRange<byte>& range = work[i].heaps[slot].range;
                table[8 * i + slot] = range.gpu + range.size - 64;
                expected += static_cast<uint32>(reinterpret_cast<uintptr>(range.gpu) >> 16);
            }
        }
        commands = begin(test);
        D3D12TestRoot root = make_root(upload(test, table, 32));
        root.output = test.readback.range.gpu;
        root.count = 32;
        bind_pso(commands, chain);
        dispatch(commands, upload(test, &root), {16, 1, 1});
        finish(test, commands);
        for (uint32 i = 0; i < 16; ++i) correct &= read[i] == expected;
        check(correct, "heaps from four threads");
        for (HeapWork& item : work)
            for (const GpuHeap& heap : item.heaps) destroy_gpu_heap(heap);
    }

    { // Compute writes vertices' draw arguments; draws with a 32-byte stride, indexed, contiguous and dispatched.
        const float corners[]{-1, -1, 0, -1, -1, 0, 1, 1, 0, 1, 1, 0};
        const uint32 indices[]{0, 1, 2, 3, 4, 5};
        const uint32 contiguous[]{3, 1, 0, 0, 3, 1, 3, 0};
        PSO* arguments = create_compute_pso(device, shader("arguments"));
        byte* args = test.storage.range.gpu + 1024;
        uint32 counts[4]{};
        for (uint32 mode = 0; mode < 4; ++mode)
        {
            commands = begin(test);
            D3D12TestRoot argument_root = make_root(nullptr);
            argument_root.output = args;
            argument_root.count = 7;
            bind_pso(commands, arguments);
            dispatch(commands, upload(test, &argument_root), {1, 1, 1});
            barrier(commands, Stage::compute, Access::shader_write, Stage::indirect | Stage::vertex, Access::indirect_read | Access::shader_read);
            const D3D12TestRoot root = make_root(upload(test, corners, 12));
            const D3D12TestRoot* gpu_root = upload(test, &root);
            begin_target(test, commands);
            bind_pso(commands, based);
            if (mode == 0) draw_indirect(commands, gpu_root, {args, 48}, 2, 32);
            if (mode == 1) draw_indirect(commands, gpu_root, {args, 16});
            if (mode == 2) draw_indexed_indirect(commands, gpu_root, {upload(test, indices, 6), 24}, IndexType::uint32, {args + 64, 20});
            if (mode == 3) draw_indirect(commands, gpu_root, {upload(test, contiguous, 8), 32}, 2);
            end_target(test, commands);
            counts[mode] = covered(test);
        }
        check(counts[0] == corner_pixels + opposite_pixels, "indirect draws with a stride");
        check(counts[1] == corner_pixels, "indirect draw");
        check(counts[2] == opposite_pixels, "indexed indirect draw");
        check(counts[3] == corner_pixels + opposite_pixels, "contiguous indirect draws");

        commands = begin(test);
        const uint32 values[]{1, 2, 3, 4, 5, 6, 7, 8};
        const void* table[]{upload(test, values, 8)};
        const uint32 zeros[8]{};
        copy_memory(commands, {upload(test, zeros, 8), 32}, {test.storage.range.gpu + 512, 32});
        barrier(commands, Stage::transfer, Access::transfer_write, Stage::compute, Access::shader_write);
        D3D12TestRoot root = make_root(upload(test, table));
        root.output = test.storage.range.gpu + 512;
        root.count = 1;
        bind_pso(commands, chain);
        dispatch_indirect(commands, upload(test, &root), {args + 96, 12});
        barrier(commands, Stage::compute, Access::shader_write, Stage::transfer, Access::transfer_read);
        copy_memory(commands, {test.storage.range.gpu + 512, 32}, gpu_range(test.readback));
        finish(test, commands);
        check(!memcmp(read, values, 28) && read[7] == 0, "indirect dispatch");
        destroy_pso(arguments);
    }

    // Clip space has y down. Culling and front faces follow the winding on the screen, so a flipped viewport swaps them.
    for (uint32 flip = 0; flip < 2; ++flip)
    {
        const Viewport viewport{.y = flip ? 64.0f : 0.0f, .width = 64, .height = flip ? -64.0f : 64.0f};
        commands = begin(test);
        const D3D12TestRoot root = make_root(upload(test, corner, 6));
        begin_target(test, commands);
        set_viewport(commands, viewport);
        bind_pso(commands, solid);
        draw(commands, upload(test, &root), 3);
        end_target(test, commands);
        check(covered(test) == corner_pixels && pixel(test, 0, flip ? 63 : 0) == ~0u && pixel(test, 0, flip ? 0 : 63) == 0, flip ?
            "flipped viewport" : "viewport");

        commands = begin(test);
        const D3D12TestRoot screen_root = make_root(upload(test, screen, 6));
        begin_target(test, commands);
        set_viewport(commands, {.x = 16, .y = flip ? 24.0f : 8.0f, .width = 32, .height = flip ? -16.0f : 16.0f});
        bind_pso(commands, solid);
        draw(commands, upload(test, &screen_root), 3);
        set_viewport(commands, viewport);
        set_scissor(commands, {.x = 2, .y = 50, .width = 5, .height = 9});
        draw(commands, upload(test, &screen_root), 3);
        end_target(test, commands);
        check(covered(test) == 32 * 16 + 5 * 9 && pixel(test, 16, 8) == ~0u && pixel(test, 47, 23) == ~0u && pixel(test, 2, 50) == ~0u &&
            pixel(test, 6, 58) == ~0u,
              "partial viewport and scissor");

        for (CullMode cull : {CullMode::none, CullMode::clockwise, CullMode::counter_clockwise})
        {
            PSO* pso = create_graphics_pso(device, {.vertex = vertex, .fragment = shader("face"), .color_targets = {color}, .rasterization = {.cull = cull}});
            for (uint32 reverse = 0; reverse < 2; ++reverse)
            {
                const float reversed[]{-1, -1, -1, 0, 0, -1};
                commands = begin(test);
                const D3D12TestRoot face_root = make_root(upload(test, reverse ? reversed : corner, 6));
                begin_target(test, commands);
                set_viewport(commands, viewport);
                bind_pso(commands, pso);
                draw(commands, upload(test, &face_root), 3);
                end_target(test, commands);
                const CullMode winding = flip == reverse ? CullMode::clockwise : CullMode::counter_clockwise;
                // As on Vulkan, counter-clockwise triangles are front faces unless they are culled.
                const bool front = (winding == CullMode::counter_clockwise) == (cull != CullMode::counter_clockwise);
                check(covered(test, front ? 0xff00ff00 : 0xff0000ff) == (winding == cull ? 0 : corner_pixels) &&
                    covered(test, 0) == 4096 - (winding == cull ? 0 : corner_pixels),
                      "culling and front face");
            }
            destroy_pso(pso);
        }
    }

    { // Index offsets. SV_VertexID and SV_InstanceID exclude them, SV_Start* provide them.
        const float vertices[]{9, 9, 9, 9, 9, 9, 9, 9, 9, 9, -1, -1, 0, -1, -1, 0};
        const uint16 indices[]{7, 7, 0, 1, 2};
        for (PSO* pso : {based, solid})
        {
            commands = begin(test);
            const D3D12TestRoot root = make_root(upload(test, vertices, 16));
            begin_target(test, commands);
            bind_pso(commands, pso);
            draw_indexed(commands, upload(test, &root), {upload(test, indices, 5), 10}, IndexType::uint16, 3, 1, 2, 5, 1);
            end_target(test, commands);
            check(pso == solid ? covered(test) == 0 : covered(test) == corner_pixels && pixel(test, 32, 0) == ~0u, "vertex offset and first instance");
        }
    }

    { // Shaders without a root. Timestamps and fragment counts.
        PSO* pso = create_graphics_pso(device, {.vertex = shader("screen"), .fragment = shader("white"), .color_targets = {color}});
        FragmentQueries* queries = create_fragment_queries(device, 4);
        uint64 ticks[2]{}, counts[3]{};
        commands = begin_commands((reset_command_pool(test.pool), test.pool)); // Binds no descriptor heaps.
        write_timestamp(commands, ticks);
        reset_fragment_queries(commands, queries);
        begin_target(test, commands);
        bind_pso(commands, pso);
        for (uint32 i = 0; i < 3; ++i)
        {
            begin_fragment_query(commands, queries, i);
            set_scissor(commands, {.width = 64, .height = 64u >> i});
            if (i) draw(commands, nullptr, 3);
            end_fragment_query(commands, queries, i);
        }
        end_render_pass(commands);
        write_timestamp(commands, ticks + 1);
        barrier(commands, Stage::color_output, Access::color_write, Stage::transfer, Access::transfer_read);
        copy_texture_to_memory(commands, test.target, gpu_range(test.readback));
        finish(test, commands);
        read_timestamps(test.pool);
        read_fragment_queries(queries, counts);
        check(covered(test) == 2048, "shaders without a root");
        check(ticks[0] && ticks[1] >= ticks[0], "timestamps");
        // WARP also counts some of the helper invocations beside the scissor.
        check(counts[0] == 0 && counts[1] >= 2048 && counts[1] < 2048 + 256 && counts[2] >= 1024 && counts[2] < 1024 + 256, "fragment queries");
        destroy_fragment_queries(queries);
        destroy_pso(pso);
    }

    { // Depth states within one pass, across passes, and depth as a texture.
        PSO* pso = create_graphics_pso(device, {.vertex = vertex, .fragment = tint, .color_targets = {color}, .depth_format = Format::d32_float});
        PSO* biased = create_graphics_pso(device, {.vertex = vertex, .fragment = tint, .color_targets = {color}, .depth_format = Format::d32_float,
                                                   .rasterization = {.depth_bias_constant = -100}});
        commands = begin(test);
        D3D12TestRoot red = make_root(upload(test, screen, 6));
        red.tint = {1, 0, 0, 1};
        red.depth = 0.25f;
        D3D12TestRoot green = make_root(upload(test, corner, 6));
        green.tint = {0, 1, 0, 1};
        green.depth = 0.375f;
        D3D12TestRoot blue = make_root(green.input);
        blue.tint = {0, 0, 1, 1};
        blue.scale = {-1, 1};
        blue.depth = 0.25f;
        D3D12TestRoot white = make_root(green.input);
        white.scale = {1, -1};
        white.depth = 0.25f;
        const DepthStencilState less{.depth_test = true, .depth_write = true, .depth_compare = CompareOp::less};
        begin_render_pass(commands, {.colors = {{.render_view = test.target_view, .load = LoadOp::clear}},
                                     .depth = {.render_view = depth_view, .load = LoadOp::clear, .clear = 0.5f}});
        bind_pso(commands, pso);
        set_depth_stencil(commands, less);
        draw(commands, upload(test, &red), 3);
        draw(commands, upload(test, &green), 3); // Behind red.
        set_depth_stencil(commands, {.depth_test = true, .depth_compare = CompareOp::greater});
        draw(commands, upload(test, &green), 3);
        end_render_pass(commands);
        barrier(commands, Stage::color_output | Stage::depth_stencil_tests, Access::color_write | Access::depth_stencil_write,
                Stage::color_output | Stage::depth_stencil_tests,
                Access::color_read | Access::color_write | Access::depth_stencil_read | Access::depth_stencil_write);
        begin_render_pass(commands, {.colors = {{.render_view = test.target_view}}, .depth = {.render_view = depth_view}});
        bind_pso(commands, pso);
        set_depth_stencil(commands, less);
        draw(commands, upload(test, &blue), 3); // Equal, fails.
        bind_pso(commands, biased);
        draw(commands, upload(test, &white), 3);
        end_target(test, commands);
        check(covered(test, 0xff00ff00) == corner_pixels && covered(test) == corner_pixels && covered(test, 0xff0000ff) == 4096 - 2 * corner_pixels &&
              pixel(test, 0, 0) == 0xff00ff00 && pixel(test, 0, 63) == ~0u, "depth states and bias");

        write_texture_descriptor(test.textures, 0, depth, TextureDescriptorType::sampled);
        commands = begin(test);
        barrier(commands, Stage::depth_stencil_tests, Access::depth_stencil_write, Stage::fragment, Access::shader_read);
        D3D12TestRoot root = make_root(upload(test, screen, 6));
        begin_target(test, commands);
        bind_pso(commands, textured);
        draw(commands, upload(test, &root), 3);
        end_target(test, commands);
        check(covered(test, 0xff000040) == 4096, "sampled depth");
        destroy_pso(pso);
        destroy_pso(biased);
    }

    { // Stencil operations, distinct references and the stencil plane as a texture.
        const TextureDesc desc{.extent = {extent, extent, 1}, .format = Format::d32_float_s8_uint, .usage = TextureUsage::depth_stencil_attachment |
            TextureUsage::sampled};
        Texture* stencil = place(test, desc);
        RenderView* view = create_render_view(stencil);
        PSO* pso = create_graphics_pso(device, {.vertex = vertex, .fragment = tint, .color_targets = {color}, .depth_format = desc.format,
            .stencil_format = desc.format});
        PSO* load = create_compute_pso(device, shader("load_stencil"));
        write_texture_descriptor(test.textures, 1, stencil, TextureDescriptorType::sampled, {.aspect = TextureAspect::stencil});
        commands = begin(test);
        initialize_texture(commands, stencil);
        D3D12TestRoot mark = make_root(upload(test, corner, 6));
        mark.tint = {0, 0, 0, 0};
        const D3D12TestRoot fill = make_root(upload(test, screen, 6));
        begin_render_pass(commands, {.colors = {{.render_view = test.target_view, .load = LoadOp::clear, .clear = {0, 0, 0, 0}}},
                                     .depth = {.render_view = view, .load = LoadOp::discard, .store = StoreOp::discard},
                                     .stencil = {.render_view = view, .load = LoadOp::clear, .clear = 3}});
        bind_pso(commands, pso);
        const StencilFaceState increment{.pass = StencilOp::increment_clamp};
        set_depth_stencil(commands, {.stencil_test = true, .front = increment, .back = increment});
        draw(commands, upload(test, &mark), 3);
        // The triangle is clockwise, hence a back face.
        set_depth_stencil(commands, {.stencil_test = true, .stencil_write_mask = 0, .front = {.compare = CompareOp::equal, .reference = 3},
                                     .back = {.compare = CompareOp::equal, .reference = 4}});
        draw(commands, upload(test, &fill), 3);
        end_render_pass(commands);
        barrier(commands, Stage::depth_stencil_tests, Access::depth_stencil_write, Stage::compute, Access::shader_read);
        D3D12TestRoot load_root = make_root(nullptr);
        load_root.output = test.storage.range.gpu;
        load_root.image = 1;
        bind_pso(commands, load);
        dispatch(commands, upload(test, &load_root), {64, 1, 1});
        barrier(commands, Stage::compute | Stage::color_output, Access::shader_write | Access::color_write, Stage::transfer, Access::transfer_read);
        copy_memory(commands, {test.storage.range.gpu, 256}, {test.readback.range.gpu + 65536, 256});
        copy_texture_to_memory(commands, test.target, gpu_range(test.readback));
        finish(test, commands);
        check(covered(test) == corner_pixels && pixel(test, 0, 0) == ~0u, "stencil test with two references");
        check(read[16384] == 4 && read[16384 + 63] == 3, "stencil plane");
        destroy_pso(pso);
        destroy_pso(load);
        destroy_render_view(view);
        destroy_texture(stencil);
    }

    { // Alpha blending, write masks, wireframe and depth clamping.
        const BlendComponentState alpha{BlendFactor::source_alpha, BlendFactor::one_minus_source_alpha};
        PSO* blend = create_graphics_pso(device, {.vertex = vertex, .fragment = tint,
            .color_targets = {{.format = Format::rgba8_unorm, .blend = {true, alpha, alpha}, .write_mask = 0b1011}}});
        PSO* wire = create_graphics_pso(device, {.vertex = vertex, .fragment = tint, .color_targets = {color}, .rasterization = {.wireframe = true}});
        PSO* clamp = create_graphics_pso(device, {.vertex = vertex, .fragment = tint, .color_targets = {color}, .rasterization = {.depth_clamp = true}});
        commands = begin(test);
        D3D12TestRoot back = make_root(upload(test, screen, 6));
        back.tint = {0.2f, 0.4f, 0.6f, 1};
        D3D12TestRoot front = make_root(back.input);
        front.tint = {1, 0, 0, 0.5f};
        begin_target(test, commands);
        bind_pso(commands, solid);
        draw(commands, upload(test, &back), 3);
        bind_pso(commands, blend);
        draw(commands, upload(test, &front), 3);
        end_target(test, commands);
        const uint32 value = pixel(test, 40, 20);
        // 0.6, 0.2, 0.6 (masked), 0.75.
        check(value == 0xbf993399 && covered(test, value) == 4096, "alpha blending and write mask");

        for (PSO* pso : {wire, solid, clamp})
        {
            commands = begin(test);
            // Move the edges away from the border.
            D3D12TestRoot root = make_root(upload(test, corner, 6));
            root.offset = {0.25f, 0.25f};
            root.depth = pso == wire ? 0.5f : 1.5f;
            begin_target(test, commands);
            bind_pso(commands, pso);
            draw(commands, upload(test, &root), 3);
            end_target(test, commands);
            const uint32 count = covered(test);
            if (pso == wire) check(count > 80 && count < 110 && pixel(test, 16, 16) == 0 && (pixel(test, 20, 7) | pixel(test, 20, 8)) &&
                (pixel(test, 7, 20) | pixel(test, 8, 20)), "wireframe");
            else check(count == (pso == clamp ? corner_pixels : 0), "depth clamp");
        }
        destroy_pso(blend);
        destroy_pso(wire);
        destroy_pso(clamp);
    }

    // Every byte of every format survives an upload and a readback, with tight and padded pitches, mips and layers.
    uint32 copied_formats = 0;
    const uint64 textures_placed = test.placed;
    for (uint32 value = 0; value < static_cast<uint32>(Format::undefined); ++value)
    {
        const Format format = static_cast<Format>(value);
        const TextureUsage usage = TextureUsage::sampled | TextureUsage::transfer_source | TextureUsage::transfer_destination;
        if (!supports_texture_format(device, format, usage)) continue;
        const TextureFormatInfo info = get_texture_format_info(format);
        const bool blocks = info.block_extent.x > 1;
        test.placed = textures_placed;
        // Odd widths for plain formats, partial blocks in the smaller mip of compressed ones.
        Texture* texture = place(test, {.type = TextureType::two_d_array, .extent = {blocks ? 12u : 13u, blocks ? 12u : 7u, 1}, .mip_levels = 2,
            .layer_count = 3, .format = format, .usage = usage});
        if (!check(texture != nullptr, "texture of a supported format")) continue;
        commands = begin(test);
        initialize_texture(commands, texture);
        const uint32 columns[]{blocks ? 3u : 13u, blocks ? 2u : 6u}, rows[]{blocks ? 3u : 7u, blocks ? 2u : 3u};
        TextureCopyDesc copies[2];
        byte* data = static_cast<byte*>(calloc(1, 65536));
        for (uint32 i = 0; i < 65536; i += 4)
        {
            // Depth values must be valid. Everything else copies as bits.
            const float number = float(i) / 65536;
            const uint32 bits = i * 2654435761u >> (format == Format::d24_unorm ? 8 : 0);
            memcpy(data + i, format == Format::d32_float ? static_cast<const void*>(&number) : &bits, 4);
        }
        byte* source = upload(test, data, 65536);
        for (uint32 mip = 0; mip < 2; ++mip)
        {
            copies[mip] = {.mip_level = mip, .row_pitch_bytes = mip ? uint64(columns[mip] + 3) * info.bytes_per_block : 0};
            if (mip) copies[mip].slice_pitch_bytes = copies[mip].row_pitch_bytes * (rows[mip] + 2);
            copy_memory_to_texture(commands, {source + mip * 32768, 32768}, texture, copies[mip]);
        }
        barrier(commands, Stage::transfer, Access::transfer_write, Stage::transfer, Access::transfer_read);
        for (uint32 mip = 0; mip < 2; ++mip) copy_texture_to_memory(commands, texture, {test.readback.range.gpu + mip * 32768, 32768}, copies[mip]);
        finish(test, commands);
        bool equal = true;
        for (uint32 mip = 0; mip < 2; ++mip)
            for (uint32 row = 0; row < 3 * rows[mip]; ++row)
            {
                const uint64 pitch = mip ? copies[mip].row_pitch_bytes : uint64(columns[mip]) * info.bytes_per_block;
                const uint64 slice = mip ? copies[mip].slice_pitch_bytes : pitch * rows[mip];
                const uint64 offset = mip * 32768 + row / rows[mip] * slice + row % rows[mip] * pitch;
                equal &= !memcmp(data + offset, test.readback.range.cpu + offset, uint64(columns[mip]) * info.bytes_per_block);
            }
        if (!check(equal, "texture copy round trip")) printf("  format %u\n", value);
        ++copied_formats;
        free(data);
        destroy_texture(texture);
    }
    test.placed = textures_placed;

    Texture* odd = place(test, {.extent = {13, 7, 1}, .srgb_views = true, .usage = TextureUsage::sampled | TextureUsage::transfer_source |
        TextureUsage::transfer_destination});
    uint32 texels[13 * 7];
    for (uint32 i = 0; i < 13 * 7; ++i) texels[i] = 0xff000000 | i * 0x010203;
    { // A tightly packed upload with an odd width, sampled in the same submission. Then only a part of it.
        write_texture_descriptor(test.textures, 2, odd, TextureDescriptorType::sampled);
        commands = begin(test);
        initialize_texture(commands, odd);
        copy_memory_to_texture(commands, {upload(test, texels, 13 * 7), sizeof(texels)}, odd);
        barrier(commands, Stage::transfer, Access::transfer_write, Stage::fragment, Access::shader_read);
        D3D12TestRoot root = make_root(upload(test, screen, 6));
        root.image = 2;
        begin_target(test, commands);
        bind_pso(commands, textured);
        draw(commands, upload(test, &root), 3);
        end_target(test, commands);
        bool equal = true;
        for (uint32 i = 0; i < 4096; ++i) equal &= pixel(test, i % 64, i / 64) == texels[(2 * (i / 64) + 1) * 7 / 128 * 13 + (2 * (i % 64) + 1) * 13 / 128];
        check(equal, "sampled upload with an odd width");
        commands = begin(test);
        copy_texture_to_memory(commands, odd, {test.readback.range.gpu + 4, 80}, {.offset = {3, 2, 0}, .extent = {5, 4, 0}});
        finish(test, commands);
        equal = true;
        for (uint32 i = 0; i < 20; ++i) equal &= read[1 + i] == texels[(2 + i / 5) * 13 + 3 + i % 5];
        check(equal, "partial texture copy");
    }

    { // Overlapping descriptor copies, an sRGB view and a view in another format.
        Texture* bits = place(test, {.format = Format::r32_float, .mutable_format = true, .usage = TextureUsage::sampled | TextureUsage::transfer_destination});
        Texture* gray = place(test, {.format = Format::rgba8_unorm, .srgb_views = true, .usage = TextureUsage::sampled | TextureUsage::transfer_destination});
        write_texture_descriptor(test.textures, 10, bits, TextureDescriptorType::sampled, {.format = Format::rgba8_unorm});
        write_texture_descriptor(test.textures, 11, gray, TextureDescriptorType::sampled, {.format = Format::rgba8_srgb});
        write_texture_descriptor(test.textures, 12, gray, TextureDescriptorType::sampled);
        copy_texture_descriptors(test.textures, 10, test.textures, 11, 3); // 10, 10, 11, 12
        copy_texture_descriptors(test.textures, 11, test.textures, 10, 3); // 10, 11, 12, 12
        const uint32 expected[]{0x11223344, 0xff808080, 0xffbcbcbc, 0xffbcbcbc};
        commands = begin(test);
        initialize_texture(commands, bits);
        initialize_texture(commands, gray);
        copy_memory_to_texture(commands, {upload(test, expected), 4}, bits);
        copy_memory_to_texture(commands, {upload(test, expected + 2), 4}, gray);
        barrier(commands, Stage::transfer, Access::transfer_write, Stage::fragment, Access::shader_read);
        begin_target(test, commands);
        bind_pso(commands, textured);
        for (uint32 i = 0; i < 4; ++i)
        {
            D3D12TestRoot root = make_root(upload(test, screen, 6));
            root.image = 10 + i;
            root.image_sampler = 1;
            set_scissor(commands, {.x = int32(16 * i), .width = 16, .height = 64});
            draw(commands, upload(test, &root), 3);
        }
        end_target(test, commands);
        check(pixel(test, 0, 0) == expected[0] && pixel(test, 16, 0) == expected[1] && pixel(test, 32, 0) == expected[2] && pixel(test, 48, 0) == expected[3],
              "descriptor copies and texture view formats");
        destroy_texture(bits);
        destroy_texture(gray);
    }

    { // Storage writes, volumes and the remaining view types.
        Texture* image = place(test, {.extent = {extent, extent, 1}, .usage = TextureUsage::storage | TextureUsage::transfer_source});
        Texture* volume = place(test, {.type = TextureType::three_d, .extent = {4, 4, 4}, .format = Format::r8_unorm, .usage = TextureUsage::sampled |
            TextureUsage::transfer_destination});
        Texture* cube = place(test, {.type = TextureType::cube, .extent = {8, 8, 1}, .mip_levels = 4, .layer_count = 6, .usage = TextureUsage::sampled |
            TextureUsage::storage});
        Texture* cubes = place(test, {.type = TextureType::cube_array, .extent = {8, 8, 1}, .layer_count = 12, .usage = TextureUsage::sampled});
        Texture* line = place(test, {.type = TextureType::one_d, .extent = {8, 1, 1}, .usage = TextureUsage::sampled | TextureUsage::storage});
        write_texture_descriptor(test.textures, 20, image, TextureDescriptorType::storage);
        write_texture_descriptor(test.textures, 21, volume, TextureDescriptorType::sampled);
        write_texture_descriptor(test.textures, 22, cube, TextureDescriptorType::sampled);
        write_texture_descriptor(test.textures, 23, cube, TextureDescriptorType::storage, {.base_mip = 2});
        write_texture_descriptor(test.textures, 24, cubes, TextureDescriptorType::sampled, {.base_layer = 6});
        write_texture_descriptor(test.textures, 25, line, TextureDescriptorType::sampled);
        write_texture_descriptor(test.textures, 26, line, TextureDescriptorType::storage);
        PSO* storage = create_compute_pso(device, shader("storage"));
        PSO* load = create_compute_pso(device, shader("load3d"));
        byte voxels[4 * 32];
        for (uint32 i = 0; i < sizeof(voxels); ++i) voxels[i] = byte(i + 1);
        commands = begin(test);
        for (Texture* texture : {image, volume, cube, cubes, line}) initialize_texture(commands, texture);
        copy_memory_to_texture(commands, {upload(test, voxels, sizeof(voxels)), sizeof(voxels)}, volume, {.slice_pitch_bytes = 32});
        barrier(commands, Stage::transfer, Access::transfer_write, Stage::compute, Access::shader_read);
        D3D12TestRoot storage_root = make_root(nullptr);
        storage_root.image = 20;
        D3D12TestRoot load_root = make_root(nullptr);
        load_root.output = test.storage.range.gpu;
        load_root.image = 21;
        bind_pso(commands, storage);
        dispatch(commands, upload(test, &storage_root), {8, 8, 1});
        bind_pso(commands, load);
        dispatch(commands, upload(test, &load_root), {16, 1, 1});
        barrier(commands, Stage::compute, Access::shader_write, Stage::transfer, Access::transfer_read);
        copy_texture_to_memory(commands, image, gpu_range(test.readback));
        copy_memory(commands, {test.storage.range.gpu, 64}, {test.readback.range.gpu + 65536, 64});
        finish(test, commands);
        bool equal = true;
        for (uint32 i = 0; i < 4096; ++i) equal &= pixel(test, i % 64, i / 64) == (0xff000000 | i / 64 << 8 | i % 64);
        check(equal, "storage texture");
        equal = true;
        for (uint32 i = 0; i < 16; ++i) equal &= read[16384 + i] == 32 * (i / 4) + i % 4 + 1;
        check(equal, "volume texture with a slice pitch");
        for (Texture* texture : {image, volume, cube, cubes, line}) destroy_texture(texture);
        destroy_pso(storage);
        destroy_pso(load);
    }

    { // 4x multisampling and a resolve, with multisampled depth.
        const TextureDesc desc{.extent = {extent, extent, 1}, .format = Format::rgba16_float, .usage = TextureUsage::color_attachment | TextureUsage::sampled};
        TextureDesc samples = desc, depth_samples = desc;
        samples.sample_count = 4;
        depth_samples.sample_count = 4;
        depth_samples.format = caps.sampled_depth;
        depth_samples.usage = TextureUsage::depth_stencil_attachment | TextureUsage::sampled;
        Texture* textures[]{place(test, samples), place(test, depth_samples), place(test, desc)};
        RenderView* views[]{create_render_view(textures[0]), create_render_view(textures[1]), create_render_view(textures[2])};
        PSO* pso = create_graphics_pso(device, {.vertex = vertex, .fragment = tint, .color_targets = {{.format = Format::rgba16_float}},
            .depth_format = caps.sampled_depth,
                                                .rasterization = {.sample_count = 4}});
        write_texture_descriptor(test.textures, 30, textures[2], TextureDescriptorType::sampled);
        write_texture_descriptor(test.textures, 31, textures[0], TextureDescriptorType::sampled);
        write_texture_descriptor(test.textures, 32, textures[1], TextureDescriptorType::sampled);
        for (uint32 discard = 0; discard < 2; ++discard)
        {
            commands = begin(test);
            if (!discard)
                for (Texture* texture : textures) initialize_texture(commands, texture);
            barrier(commands, Stage::color_output | Stage::depth_stencil_tests | Stage::fragment, Access::color_write | Access::depth_stencil_write |
                Access::shader_read,
                    Stage::color_output | Stage::depth_stencil_tests, Access::color_write | Access::depth_stencil_write);
            begin_render_pass(commands, {.colors = {{.render_view = views[0], .load = LoadOp::clear, .store = discard ? StoreOp::discard : StoreOp::store,
                .clear = {0, 0, 0, 0}, .resolve = views[2]}},
                                         .depth = {.render_view = views[1], .load = LoadOp::clear, .store = StoreOp::discard}});
            bind_pso(commands, pso);
            set_depth_stencil(commands, {.depth_test = true, .depth_write = true});
            const D3D12TestRoot triangle = make_root(upload(test, corner, 6));
            D3D12TestRoot root = make_root(upload(test, screen, 6));
            root.image = 30;
            draw(commands, upload(test, &triangle), 3);
            end_render_pass(commands);
            barrier(commands, Stage::color_output, Access::color_write, Stage::fragment, Access::shader_read);
            begin_target(test, commands);
            bind_pso(commands, textured);
            draw(commands, upload(test, &root), 3);
            end_target(test, commands);
            const uint32 edge = pixel(test, 20, 11) & 0xff;
            check(covered(test) >= corner_pixels - 40 && pixel(test, 0, 0) == ~0u && pixel(test, 40, 40) == 0 && edge > 32 && edge < 224,
                "multisample resolve");
        }
        for (RenderView* view : views) destroy_render_view(view);
        for (Texture* texture : textures) destroy_texture(texture);
        destroy_pso(pso);
    }

    { // A render pass that continues in a second command buffer.
        reset_command_pool(test.pool);
        CommandBuffer* parts[]{begin_commands(test.pool), begin_commands(test.pool)}; // Open at the same time.
        const D3D12TestRoot root = make_root(upload(test, corner, 6));
        const D3D12TestRoot* gpu_root = upload(test, &root);
        const ColorAttachment attachment{.render_view = test.target_view, .load = LoadOp::clear, .clear = {0, 0, 0, 0}};
        for (uint32 part = 0; part < 2; ++part)
        {
            begin_render_pass(parts[part], {.colors = {attachment}}, part ? RenderingFlags::resuming : RenderingFlags::suspending);
            bind_pso(parts[part], solid);
            if (part) set_viewport(parts[part], {.y = 64, .width = 64, .height = -64});
            draw(parts[part], gpu_root, 3);
            end_render_pass(parts[part]);
        }
        end_commands(parts[0]);
        barrier(parts[1], Stage::color_output, Access::color_write, Stage::transfer, Access::transfer_read);
        copy_texture_to_memory(parts[1], test.target, gpu_range(test.readback));
        end_commands(parts[1]);
        submit(device, {.commands = parts, .waits = {{test.timeline, test.submitted}}, .completion = {test.timeline, test.submitted + 1}});
        wait_timeline({test.timeline, ++test.submitted});
        test.used = 0;
        check(covered(test) == 2 * corner_pixels, "suspended render pass");
    }

    { // Two frames in flight. Each creates a texture in memory another frame used, and retires its own two frames later.
        CommandPool* pools[]{create_command_pool(device), create_command_pool(device)};
        const TextureDesc desc{.extent = {256, 256, 1}, .usage = TextureUsage::sampled | TextureUsage::transfer_destination};
        const SizeAlign requirement = get_texture_size_align(device, desc);
        const uint64 offset = (test.placed + requirement.align - 1) / requirement.align * requirement.align;
        Texture* textures[2]{};
        GpuHeap staging[2]{};
        uint32 correct = 0;
        const uint64 base = test.submitted;
        for (uint32 frame = 0; frame < 10; ++frame)
        {
            const uint32 slot = frame % 2;
            if (frame >= 2)
            {
                wait_timeline({test.timeline, base + frame - 1});
                correct += read[slot * 4096] == 0xff000000 + (frame - 2) * 7 && read[slot * 4096 + 4095] == 0xff000000 + (frame - 2) * 7;
                destroy_texture(textures[slot]);
                destroy_gpu_heap(staging[slot]);
            }
            if (frame >= 8) continue;
            staging[slot] = create_gpu_heap(device, 256 * 256 * 4 + 1024);
            uint32* pixels = reinterpret_cast<uint32*>(staging[slot].range.cpu);
            for (uint32 i = 0; i < 256 * 256; ++i) pixels[i] = 0xff000000 + frame * 7;
            D3D12TestRoot root = make_root(staging[slot].range.gpu + 256 * 256 * 4 + 512);
            root.image = 40 + slot;
            memcpy(staging[slot].range.cpu + 256 * 256 * 4, &root, sizeof(root));
            memcpy(staging[slot].range.cpu + 256 * 256 * 4 + 512, screen, sizeof(screen));
            textures[slot] = create_texture(device, desc, test.memory, offset + slot * requirement.size);
            write_texture_descriptor(test.textures, 40 + slot, textures[slot], TextureDescriptorType::sampled);
            reset_command_pool(pools[slot]);
            commands = begin_commands(pools[slot]);
            set_texture_descriptor_heap(commands, test.textures);
            set_sampler_descriptor_heap(commands, test.samplers);
            initialize_texture(commands, textures[slot]);
            copy_memory_to_texture(commands, {staging[slot].range.gpu, 256 * 256 * 4}, textures[slot]);
            barrier(commands, Stage::transfer | Stage::color_output, Access::transfer_write | Access::transfer_read, Stage::fragment | Stage::color_output,
                Access::shader_read | Access::color_write);
            begin_target(test, commands);
            bind_pso(commands, textured);
            draw(commands, staging[slot].range.gpu + 256 * 256 * 4, 3);
            end_render_pass(commands);
            barrier(commands, Stage::color_output, Access::color_write, Stage::transfer, Access::transfer_read);
            copy_texture_to_memory(commands, test.target, {test.readback.range.gpu + slot * 16384, 16384});
            barrier(commands, Stage::transfer, Access::transfer_write, Stage::host, Access::host_read);
            end_commands(commands);
            submit(device, {.commands = {commands}, .completion = {test.timeline, ++test.submitted}});
        }
        check(correct == 8, "texture reuse with two frames in flight");
        for (CommandPool* pool : pools) destroy_command_pool(pool);
    }

    { // Threads record with one PSO and create its variants at the same time.
        PSO* pso = create_graphics_pso(device, {.vertex = vertex, .fragment = tint, .color_targets = {color}, .depth_format = Format::d32_float});
        const TextureDesc color_desc{.extent = {extent, extent, 1}, .usage = TextureUsage::color_attachment | TextureUsage::transfer_source};
        const TextureDesc depth_desc{.extent = {extent, extent, 1}, .format = Format::d32_float, .usage = TextureUsage::depth_stencil_attachment};
        const D3D12TestRoot root = make_root(upload(test, screen, 6));
        const D3D12TestRoot* gpu_root = upload(test, &root);
        ThreadWork work[4];
        Texture* textures[8];
        CommandBuffer* buffers[4];
        HANDLE threads[4];
        for (uint32 i = 0; i < 4; ++i)
        {
            textures[2 * i] = place(test, color_desc);
            textures[2 * i + 1] = place(test, depth_desc);
            CommandPool* pool = create_command_pool(device);
            buffers[i] = begin_commands(pool);
            initialize_texture(buffers[i], textures[2 * i]);
            initialize_texture(buffers[i], textures[2 * i + 1]);
            work[i] = {pso, gpu_root, pool, buffers[i], create_render_view(textures[2 * i]), create_render_view(textures[2 * i + 1])};
        }
        for (uint32 i = 0; i < 4; ++i) threads[i] = CreateThread(nullptr, 0, record_thread, &work[i], 0, nullptr);
        WaitForMultipleObjects(4, threads, TRUE, INFINITE);
        for (uint32 i = 0; i < 4; ++i)
        {
            CloseHandle(threads[i]);
            barrier(buffers[i], Stage::color_output, Access::color_write, Stage::transfer, Access::transfer_read);
            copy_texture_to_memory(buffers[i], textures[2 * i], {test.readback.range.gpu + i * 16384, 16384});
            end_commands(buffers[i]);
        }
        submit(device, {.commands = buffers, .completion = {test.timeline, ++test.submitted}});
        wait_timeline({test.timeline, test.submitted});
        test.used = 0;
        uint32 lit = 0;
        for (uint32 i = 0; i < 4 * 4096; ++i) lit += read[i] == ~0u;
        check(lit == 4 * 4096, "pipeline variants on four threads");
        for (uint32 i = 0; i < 4; ++i)
        {
            destroy_command_pool(work[i].pool);
            destroy_render_view(work[i].color);
            destroy_render_view(work[i].depth);
            destroy_texture(textures[2 * i]);
            destroy_texture(textures[2 * i + 1]);
        }
        destroy_pso(pso);
    }
    { // Every stage with each access that is valid for it on Vulkan, and some merged scopes, before and after each other.
        const Access any = Access::transfer_read | Access::transfer_write | Access::shader_read | Access::shader_write | Access::color_read |
            Access::color_write | Access::depth_stencil_read | Access::depth_stencil_write | Access::indirect_read | Access::index_read |
            Access::descriptor_read;
        const Access attachment_writes = Access::color_write | Access::depth_stencil_write;
        const Stage raster = Stage::color_output | Stage::depth_stencil_tests;
        const struct
        {
            Stage stage;
            Access accesses;
        } valid[]{
            {Stage::none, Access::none},
            {Stage::indirect, Access::indirect_read},
            {Stage::dispatch_indirect, Access::indirect_read},
            {Stage::index_input, Access::index_read},
            {Stage::vertex, Access::shader_read | Access::shader_write | Access::descriptor_read},
            {Stage::task, Access::shader_read | Access::shader_write | Access::descriptor_read},
            {Stage::mesh, Access::shader_read | Access::shader_write | Access::descriptor_read},
            {Stage::fragment, Access::shader_read | Access::shader_write | Access::descriptor_read},
            {Stage::compute, Access::shader_read | Access::shader_write | Access::descriptor_read},
            {Stage::depth_stencil_tests, Access::depth_stencil_read | Access::depth_stencil_write},
            {Stage::color_output, Access::color_read | Access::color_write},
            {Stage::transfer, Access::transfer_read | Access::transfer_write},
            {Stage::host, Access::host_read | Access::host_write},
            {Stage::all_commands, any},
        }, merged[]{
            {Stage::vertex | Stage::index_input | Stage::fragment | Stage::compute | Stage::indirect,
             Access::index_read | Access::shader_read | Access::shader_write | Access::indirect_read},
            {Stage::vertex | Stage::indirect, Access::shader_read | Access::indirect_read},
            {Stage::indirect | Stage::vertex | Stage::compute, Access::shader_write},
            {raster, attachment_writes},
            {raster, attachment_writes | Access::depth_stencil_read | Access::color_read},
            {raster | Stage::fragment | Stage::transfer, attachment_writes | Access::transfer_read | Access::shader_read},
            {raster | Stage::fragment, attachment_writes | Access::color_read | Access::depth_stencil_read | Access::shader_read},
            {Stage::compute | Stage::transfer, Access::shader_write | Access::transfer_write},
            {Stage::compute | Stage::color_output, Access::none},
            {Stage::all_commands | Stage::host, any | Access::host_read | Access::host_write},
        };
        Stage stages[64];
        Access accesses[64];
        uint32 scope_count = 0;
        for (const auto& scope : valid)
            for (uint32 bit = 0; bit < 14; ++bit)
            {
                const uint64 access = bit < 13 ? static_cast<uint64>(scope.accesses) & uint64{1} << bit : 0; // Also without any access.
                if (bit < 13 && !access) continue;
                stages[scope_count] = scope.stage;
                accesses[scope_count++] = static_cast<Access>(access);
            }
        for (const auto& scope : merged)
        {
            stages[scope_count] = scope.stage;
            accesses[scope_count++] = scope.accesses;
        }
        commands = begin(test);
        for (uint32 i = 0; i < scope_count * scope_count; ++i)
        {
            barrier(commands, stages[i / scope_count], accesses[i / scope_count], stages[i % scope_count], accesses[i % scope_count]);
            copy_memory(commands, {test.storage.range.gpu, 4}, {test.storage.range.gpu + 16, 4}); // Flushes the barrier.
        }
        finish(test, commands);
        check(scope_count == 61 && messages == 0, "barrier scopes");
    }

    { // Clears stay inside the render area when an attachment is larger.
        const TextureDesc desc{.extent = {2 * extent, extent, 1}, .format = Format::d32_float,
                               .usage = TextureUsage::depth_stencil_attachment | TextureUsage::transfer_source};
        Texture* large = place(test, desc);
        RenderView* view = create_render_view(large);
        commands = begin(test);
        initialize_texture(commands, large);
        begin_render_pass(commands, {.depth = {.render_view = view, .load = LoadOp::clear, .clear = 1}});
        end_render_pass(commands);
        barrier(commands, Stage::depth_stencil_tests, Access::depth_stencil_write, Stage::depth_stencil_tests, Access::depth_stencil_write);
        begin_render_pass(commands, {.colors = {{.render_view = test.target_view, .load = LoadOp::clear}},
                                     .depth = {.render_view = view, .load = LoadOp::clear, .clear = 0.25f}});
        end_render_pass(commands);
        barrier(commands, Stage::depth_stencil_tests, Access::depth_stencil_write, Stage::transfer, Access::transfer_read);
        copy_texture_to_memory(commands, large, gpu_range(test.readback));
        finish(test, commands);
        const float* values = reinterpret_cast<const float*>(test.readback.range.cpu);
        bool correct = true;
        for (uint32 i = 0; i < 2 * extent * extent; ++i) correct &= values[i] == (i % (2 * extent) < extent ? 0.25f : 1.0f);
        check(correct, "clears inside the render area");
        destroy_render_view(view);
        destroy_texture(large);
    }
    wait_idle(device);
    check(messages == 0 && spurious < 4, "no messages from valid use");

    // Failures return null or an error and report a reason.
    messages = 0;
    byte code[256]{'S', 'P', 'V'};
    check_failure(!create_compute_pso(device, {.code = {code, sizeof(code)}}), "shader that is no container");
    memcpy(code, "DXBC", 4);
    check_failure(!create_compute_pso(device, {.code = {code, sizeof(code)}}), "damaged container");
    check_failure(!create_graphics_pso(device, {.fragment = tint, .color_targets = {color}}), "missing vertex shader");
    check_failure(!create_mesh_pso(device, {.mesh = vertex}), "mesh pipeline");
    for (MemoryType memory : {MemoryType::cpu_visible, MemoryType::gpu_only, MemoryType::readback, MemoryType::gpu_upload})
    {
        const uint64 limit = memory == MemoryType::gpu_only && !warp ? uint64{1023} << 32 : largest;
        for (uint64 excess : {uint64{1}, uint64{1} << 20, uint64{1} << 30})
            check_failure(!create_gpu_heap(device, limit + excess, memory).owner, "heap over the limit");
    }
    check_failure(!create_sampler_descriptor_heap(device, 5000), "sampler heap capacity");
    check_failure(!get_texture_size_align(device, {.extent = {64, 64, 1}, .format = Format::bc7_unorm, .usage = TextureUsage::color_attachment}).size,
        "compressed attachment");
    check_failure(!get_texture_size_align(device, {.extent = {64, 64, 1}, .format = Format::astc_4x4_unorm}).size, "unsupported format");
    check_failure(!get_texture_size_align(device, {.extent = {100000, 64, 1}}).size, "texture too large");
    check_failure(!create_texture(device, {.extent = {4096, 4096, 1}}, test.memory, 0), "texture beyond its heap");
    static GpuHeap heaps[1024];
    uint32 heap_count = 0;
    while (heap_count < 1024 && (heaps[heap_count] = create_gpu_heap(device, 16)).owner) ++heap_count;
    check_failure(heap_count == 1017, "1023 live GPU heaps");
    if (!warp)
    { // A large heap needs two free windows in a row.
        destroy_gpu_heap(heaps[500]);
        destroy_gpu_heap(heaps[502]);
        check_failure(!create_gpu_heap(device, uint64{5} << 30, MemoryType::gpu_only).owner, "no two windows in a row");
        destroy_gpu_heap(heaps[501]);
        const GpuHeap large = create_gpu_heap(device, uint64{5} << 30, MemoryType::gpu_only);
        check(large.owner && messages == 0, "two windows in a row");
        destroy_gpu_heap(large);
        for (uint32 i = 500; i < 503; ++i) heaps[i] = {};
    }
    for (uint32 i = 0; i < heap_count; ++i) destroy_gpu_heap(heaps[i]);

    for (PSO* pso : {chain, solid, textured, based}) destroy_pso(pso);
    destroy_command_pool(load.pool);
    destroy_gpu_heap(load.heap);
    destroy_gpu_heap(first);
    destroy_gpu_heap(second);
    destroy_gpu_heap(test.upload);
    destroy_gpu_heap(test.readback);
    destroy_gpu_heap(test.storage);
    destroy_render_view(test.target_view);
    destroy_render_view(depth_view);
    destroy_texture(test.target);
    destroy_texture(depth);
    destroy_texture(odd);
    destroy_texture_heap(test.memory);
    destroy_command_pool(test.pool);
    destroy_timeline_semaphore(test.timeline);
    destroy_texture_descriptor_heap(test.textures);
    destroy_sampler_descriptor_heap(test.samplers);
    destroy_device(device);
    check(messages == 0, "no messages or leaks at shutdown");
    printf("%d checks, %d failures, %u formats copied, %d spurious reports\n", checks, failures, copied_formats, spurious);
    return failures != 0;
}
