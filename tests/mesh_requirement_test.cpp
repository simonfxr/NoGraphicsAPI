#include <NoGraphicsAPI/NoGraphicsAPI.hpp>

#include <stdio.h>

// Every device usable without mesh shaders is rejected by default exactly when it has none.
int main()
{
    gpu::uint32 tested = 0;
    for (gpu::uint32 index = 0; index < 8; ++index)
    {
        const gpu::DeviceInit optional = gpu::create_device(
            {.timestamp_query_count = 0, .allow_descriptor_buffer_fallback = true, .require_mesh_shaders = false, .device_index = index});
        if (!optional.device) continue;
        const gpu::DeviceCaps caps = gpu::get_device_caps(optional.device);
        const bool refused = caps.mesh_shaders || !gpu::create_mesh_pso(optional.device, {});
        printf("%s: mesh shaders %s\n", caps.device_name, caps.mesh_shaders ? "yes" : "no");
        gpu::destroy_device(optional.device);
        const gpu::DeviceInit required = gpu::create_device({.timestamp_query_count = 0, .allow_descriptor_buffer_fallback = true, .device_index = index});
        const bool accepted = required.device != nullptr;
        if (accepted) gpu::destroy_device(required.device);
        if (!refused || accepted != caps.mesh_shaders || (!accepted && required.error != gpu::Error::unsupported)) return 1;
        ++tested;
    }
    return tested ? 0 : 77;
}
