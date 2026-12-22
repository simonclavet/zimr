# The Stanford bunny

`bunny.obj` is the Stanford bunny's `bun_zipper` mesh (35,947 positions, 69,451 triangles, no normals, no texture
coordinates), from the Stanford 3D Scanning Repository (http://graphics.stanford.edu/data/3Dscanrep/), whose page
states the terms of its use and the acknowledgement it asks for.

Until Dec 21 (asset_pipeline_plan.md, S6) it was three identical copies, `examples/shadowmap/bunny.obj`,
`examples/decals/bunny.obj` and `examples/obj_bunny/bunny.obj`. The pages read it through the asset table's `bunny`
row, and the proxy meshes `bunny_proxy` and `cel_bunny_proxy` are baked from it.
