# Anisotropy Barn Lamp

Khronos's glTF sample model "Anisotropy Barn Lamp" (`AnisotropyBarnLamp.glb`): a wall-mounted brushed-copper barn
lamp with a clear refractive glass bulb (`KHR_materials_transmission`, `KHR_materials_volume`) enclosing an emissive
tungsten filament (`KHR_materials_emissive_strength = 25`), 10,203 triangles and four 2048 x 2048 PNG PBR maps.

Read through the asset table (`assets/assets.zon`): the row `barn_lamp_rt` bakes this file through
`tools/bake_model.zig` at `map_edge = 512` for `zimr_raytracer_v2` so web and standalone builds stay compact while
preserving the brushed-copper, refractive glass, and glowing filament materials.

## Licence

As Khronos's glTF-Sample-Assets lists it (`Models/AnisotropyBarnLamp`):

- Copyright 2023, Wayfair, LLC - Creative Commons Attribution 4.0 International (CC BY 4.0)
  (https://creativecommons.org/licenses/by/4.0/legalcode).
- Model and textures by Eric Chadwick.
