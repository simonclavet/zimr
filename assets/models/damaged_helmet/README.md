# Damaged Helmet

Khronos's glTF sample model "Damaged Helmet": one mesh and its five 2048 x 2048 JPEG maps - base colour,
metallic/roughness, emissive, occlusion and normal - in one binary glTF.

| file | was | what it is |
|---|---|---|
| `damaged_helmet.glb` | `examples/assets/DamagedHelmet.glb`, `examples/damaged_helmet/DamagedHelmet.glb` and `examples/helmet_sw/damaged_helmet.glb`: three identical copies | the model as Khronos publishes it, unchanged |

Made one file here on Dec 20 (helmet_maps_plan.md, H4). Read through the asset table: the row `damaged_helmet` is
this file baked by `tools/bake_model.zig` - a change to the original: its progressive metallic/roughness map written
again as a baseline JPEG, the rest as it was - which every helmet page loads; `damaged_helmet_source` is this file as
it is (what asset_costs measures the bake against); `helmet_proxy` bakes helmet_sw's corner from it.

## Licence

As Khronos's glTF-Sample-Assets lists it (`Models/DamagedHelmet`, read Dec 20):

- 2018, ctxwing - the rebuild and the conversion to glTF: Creative Commons Attribution 4.0 International (CC BY 4.0).
- 2016, theblueturtle_ - the earlier version of the model: Creative Commons Attribution-NonCommercial 4.0
  International (CC BY-NC 4.0).

Khronos's older glTF-Sample-Models, archived since Dec 2023, credited theblueturtle_ alone - "Battle Damaged Sci-fi
Helmet - PBR" (https://sketchfab.com/models/b81008d513954189a063ff901f7abfe4) - under a Creative Commons
Attribution-NonCommercial license. The non-commercial terms come with the model.
