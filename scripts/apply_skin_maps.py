"""Non-destructive Blender scene copy with GNM-native UDIM PBR maps.
Only apply texture assets with explicit license/ownership and GNM Body UV alignment.
"""
import argparse
from pathlib import Path
import bpy
import numpy as np
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--scene",type=Path,required=True)
    p.add_argument("--uv",type=Path,default=Path("assets/gnm-body-uv.npz"))
    p.add_argument("--albedo",type=Path,required=True)
    p.add_argument("--normal",type=Path)
    p.add_argument("--roughness",type=Path)
    p.add_argument("--dest",type=Path,required=True)
    p.add_argument("--preview",type=Path)
    a=p.parse_args()
    if a.dest.resolve()==a.scene.resolve():raise ValueError("Preserve input scene")
    bpy.ops.wm.open_mainfile(filepath=str(a.scene.resolve()))
    obj=bpy.data.objects["Bear synthetic performer"];mesh=obj.data
    c=np.load(a.uv,allow_pickle=False)
    actual=np.empty(len(mesh.loops),dtype=np.int32);mesh.loops.foreach_get("vertex_index",actual)
    if not np.array_equal(actual.reshape(-1,3),c["faces"]):raise ValueError("GNM triangle order mismatch; cannot safely reuse UV texture")
    uv=mesh.uv_layers.get("GNM_Body_UDIM") or mesh.uv_layers.new(name="GNM_Body_UDIM")
    uv.data.foreach_set("uv",c["uv"].astype(np.float32).ravel())
    mesh.uv_layers.active=uv
    mat=next(m for m in mesh.materials if m.name.startswith("Skin / "))
    skin_index=list(mesh.materials).index(mat)
    material_ids=np.array([p.material_index for p in mesh.polygons])
    xy=np.floor(c["uv"][material_ids==skin_index]).astype(int)
    required=set((1001+xy[...,0]+10*xy[...,1]).ravel().tolist())
    tree=mat.node_tree;nodes=tree.nodes;links=tree.links
    coord=nodes.new("ShaderNodeUVMap");coord.uv_map=uv.name
    def image(path,linear):
        node=nodes.new("ShaderNodeTexImage")
        pattern=str(path.resolve())
        if "<UDIM>" not in pattern:
            raise ValueError(f"Use a <UDIM> path; skin needs tiles {sorted(required)}")
        for tile in required:
            if not Path(pattern.replace("<UDIM>",str(tile))).is_file():
                raise FileNotFoundError(f"Missing skin tile {tile}: {pattern}")
        node.image=bpy.data.images.load(pattern.replace("<UDIM>",str(min(required))),check_existing=False)
        node.image.source="TILED";node.image.filepath=pattern
        for tile in sorted(required):
            if tile not in {t.number for t in node.image.tiles}:node.image.tiles.new(tile)
        node.image.reload()
        if linear:node.image.colorspace_settings.name="Non-Color"
        node.extension="CLIP";links.new(coord.outputs["UV"],node.inputs["Vector"])
        return node
    # Preserve the existing procedural scalp, collar, micro bump and SSS.
    ramp=next(n for n in nodes if n.bl_idname=="ShaderNodeValToRGB")
    old=next(l for l in links if l.from_node==ramp)
    socket=old.to_socket;links.remove(old);links.new(image(a.albedo,False).outputs["Color"],socket)
    bs=nodes.get("Principled BSDF")
    if a.roughness:links.new(image(a.roughness,True).outputs["Color"],bs.inputs["Roughness"])
    if a.normal:
        normal=nodes.new("ShaderNodeNormalMap");normal.uv_map=uv.name
        links.new(image(a.normal,True).outputs["Color"],normal.inputs["Color"])
        bump=next(n for n in nodes if n.bl_idname=="ShaderNodeBump")
        links.new(normal.outputs["Normal"],bump.inputs["Normal"])
    a.dest.parent.mkdir(parents=True,exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(a.dest.resolve()))
    if a.preview:
        scene=bpy.context.scene;scene.render.resolution_percentage=50;scene.cycles.samples=16;scene.render.filepath=str(a.preview.resolve());bpy.ops.render.render(write_still=True)
    print(f"GNM-native UV and required skin tiles {sorted(required)} attached to scene copy")
if __name__=="__main__":main()
