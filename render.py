"""CURVATURE v2: Blender (Cycles) scene driven per-frame from sim.py, plus 2D post (bloom, captions, labels, trails).
usage: python3 render.py START END OUTDIR [scale] [samples]"""
import sys, os, math, time
import numpy as np, cv2
import bpy
import cairocffi as cairo
import sim
from sim import s1, lerp

START, END, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
SCALE = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
SAMPLES = int(sys.argv[5]) if len(sys.argv) > 5 else 40
W, H = int(1080 * SCALE) // 2 * 2, int(1920 * SCALE) // 2 * 2
os.makedirs(OUT, exist_ok=True)
FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")

# ================================================================ scene
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
cy = sc.cycles
cy.device = "CPU"; cy.samples = SAMPLES; cy.use_adaptive_sampling = True; cy.adaptive_threshold = 0.04
cy.use_denoising = True
cy.max_bounces = 4; cy.diffuse_bounces = 2; cy.glossy_bounces = 2; cy.transmission_bounces = 0
cy.transparent_max_bounces = 12; cy.caustics_reflective = False; cy.caustics_refractive = False
cy.sample_clamp_indirect = 4.0
sc.render.resolution_x, sc.render.resolution_y = W, H
sc.render.resolution_percentage = 100
sc.render.use_persistent_data = True
sc.render.image_settings.file_format = "PNG"
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - Medium High Contrast"
sc.render.threads_mode = "AUTO"

world = bpy.data.worlds.new("w"); sc.world = world; world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs[0].default_value = (0.012, 0.016, 0.026, 1); bg.inputs[1].default_value = 1.0


def node(nt, typ, **kw):
    n = nt.nodes.new(typ)
    for k, v in kw.items(): setattr(n, k, v)
    return n


# ---------------- sheet
NQ = 300
u = np.linspace(-1, 1, NQ + 1)
WARP = np.sign(u) * np.abs(u) ** 1.8
gx, gy = np.meshgrid(WARP, WARP)
nv = (NQ + 1) ** 2
idx = np.arange(nv).reshape(NQ + 1, NQ + 1)
faces = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4)
me = bpy.data.meshes.new("sheet")
me.vertices.add(nv); me.loops.add(len(faces) * 4); me.polygons.add(len(faces))
me.loops.foreach_set("vertex_index", faces.ravel().astype(np.int32))
me.polygons.foreach_set("loop_start", (np.arange(len(faces)) * 4).astype(np.int32))
me.vertices.foreach_set("co", np.zeros(nv * 3, np.float32))
me.update(); me.validate()
me.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
uvl = me.uv_layers.new(name="UVMap")
LOOP_V = faces.ravel()
sheet = bpy.data.objects.new("sheet", me); sc.collection.objects.link(sheet)

msheet = bpy.data.materials.new("sheet"); msheet.use_nodes = True
nt = msheet.node_tree; nt.nodes.clear()
outn = node(nt, "ShaderNodeOutputMaterial")
pb = node(nt, "ShaderNodeBsdfPrincipled")
pb.inputs["Base Color"].default_value = (0.075, 0.095, 0.14, 1)
pb.inputs["Roughness"].default_value = 0.36
pb.inputs["Specular IOR Level"].default_value = 0.6
uvn = node(nt, "ShaderNodeUVMap"); uvn.uv_map = "UVMap"
sep = node(nt, "ShaderNodeSeparateXYZ"); nt.links.new(uvn.outputs["UV"], sep.inputs[0])
GRID_SC = node(nt, "ShaderNodeValue"); GRID_SC.outputs[0].default_value = 1 / 6.0
GRID_OP = node(nt, "ShaderNodeValue"); GRID_OP.outputs[0].default_value = 0.1
masks = []
for ax in (0, 1):
    m1 = node(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(sep.outputs[ax], m1.inputs[0]); nt.links.new(GRID_SC.outputs[0], m1.inputs[1])
    pp = node(nt, "ShaderNodeMath", operation="PINGPONG"); pp.inputs[1].default_value = 0.5
    nt.links.new(m1.outputs[0], pp.inputs[0])
    mr = node(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    mr.inputs["From Min"].default_value = 0.0; mr.inputs["From Max"].default_value = 0.035
    mr.inputs["To Min"].default_value = 1.0; mr.inputs["To Max"].default_value = 0.0
    nt.links.new(pp.outputs[0], mr.inputs["Value"]); masks.append(mr)
mx = node(nt, "ShaderNodeMath", operation="MAXIMUM")
nt.links.new(masks[0].outputs[0], mx.inputs[0]); nt.links.new(masks[1].outputs[0], mx.inputs[1])
gm = node(nt, "ShaderNodeMath", operation="MULTIPLY")
nt.links.new(mx.outputs[0], gm.inputs[0]); nt.links.new(GRID_OP.outputs[0], gm.inputs[1])
em = node(nt, "ShaderNodeEmission"); em.inputs["Color"].default_value = (0.42, 0.62, 1.0, 1)
nt.links.new(gm.outputs[0], em.inputs["Strength"])
add = node(nt, "ShaderNodeAddShader")
nt.links.new(pb.outputs[0], add.inputs[0]); nt.links.new(em.outputs[0], add.inputs[1])
camd = node(nt, "ShaderNodeCameraData")
FOG = node(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
FOG.inputs["To Min"].default_value = 0.0; FOG.inputs["To Max"].default_value = 1.0
nt.links.new(camd.outputs["View Distance"], FOG.inputs["Value"])
haze = node(nt, "ShaderNodeEmission"); haze.inputs["Color"].default_value = (0.07, 0.085, 0.115, 1)
haze.inputs["Strength"].default_value = 1.0
mixs = node(nt, "ShaderNodeMixShader")
nt.links.new(FOG.outputs[0], mixs.inputs[0]); nt.links.new(add.outputs[0], mixs.inputs[1]); nt.links.new(haze.outputs[0], mixs.inputs[2])
nt.links.new(mixs.outputs[0], outn.inputs["Surface"])
sheet.data.materials.append(msheet)

# ---------------- particle cloud (mesh verts -> points via geometry nodes)
NP = max(sim.NA, sim.NB, sim.NC + sim.NT)
pm = bpy.data.meshes.new("dust"); pm.vertices.add(NP)
pm.attributes.new("rad", "FLOAT", "POINT"); pm.attributes.new("col", "FLOAT_COLOR", "POINT")
dust = bpy.data.objects.new("dust", pm); sc.collection.objects.link(dust)
ng = bpy.data.node_groups.new("pts", "GeometryNodeTree")
ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
gi = ng.nodes.new("NodeGroupInput"); go = ng.nodes.new("NodeGroupOutput")
m2p = ng.nodes.new("GeometryNodeMeshToPoints")
na = ng.nodes.new("GeometryNodeInputNamedAttribute"); na.data_type = "FLOAT"; na.inputs["Name"].default_value = "rad"
smat = ng.nodes.new("GeometryNodeSetMaterial")
ng.links.new(gi.outputs[0], m2p.inputs["Mesh"]); ng.links.new(na.outputs["Attribute"], m2p.inputs["Radius"])
ng.links.new(m2p.outputs[0], smat.inputs["Geometry"]); ng.links.new(smat.outputs[0], go.inputs[0])
mdust = bpy.data.materials.new("dust"); mdust.use_nodes = True
dn = mdust.node_tree; dn.nodes.clear()
do = node(dn, "ShaderNodeOutputMaterial"); de = node(dn, "ShaderNodeEmission")
at = node(dn, "ShaderNodeAttribute"); at.attribute_name = "col"
DUST_S = node(dn, "ShaderNodeValue"); DUST_S.outputs[0].default_value = 6.0
dn.links.new(at.outputs["Color"], de.inputs["Color"]); dn.links.new(DUST_S.outputs[0], de.inputs["Strength"])
dtr = node(dn, "ShaderNodeBsdfTransparent"); dadd = node(dn, "ShaderNodeAddShader")
dn.links.new(de.outputs[0], dadd.inputs[0]); dn.links.new(dtr.outputs[0], dadd.inputs[1])
dn.links.new(dadd.outputs[0], do.inputs["Surface"])
smat.inputs["Material"].default_value = mdust
mod = dust.modifiers.new("pts", "NODES"); mod.node_group = ng
dust.visible_shadow = False


# ---------------- bodies
def sphere_obj(name, seg=48):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=seg, ring_count=seg // 2, radius=1)
    o = bpy.context.active_object; o.name = name
    bpy.ops.object.shade_smooth()
    return o


def emissive(name, rgb, strength):
    m = bpy.data.materials.new(name); m.use_nodes = True
    n = m.node_tree; n.nodes.clear()
    o = node(n, "ShaderNodeOutputMaterial"); e = node(n, "ShaderNodeEmission")
    e.inputs["Color"].default_value = (*rgb, 1); e.inputs["Strength"].default_value = strength
    n.links.new(e.outputs[0], o.inputs["Surface"]); return m, e


def planet_mat(name, rgb, bands):
    m = bpy.data.materials.new(name); m.use_nodes = True
    n = m.node_tree; p = n.nodes["Principled BSDF"]
    p.inputs["Roughness"].default_value = 0.6
    tc = node(n, "ShaderNodeTexCoord"); nz = node(n, "ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 3.0; nz.inputs["Detail"].default_value = 6
    mp = node(n, "ShaderNodeMapping"); mp.inputs["Scale"].default_value = (0.4, 0.4, 6.0) if bands else (1, 1, 1)
    n.links.new(tc.outputs["Object"], mp.inputs[0]); n.links.new(mp.outputs[0], nz.inputs["Vector"])
    cr = node(n, "ShaderNodeValToRGB")
    cr.color_ramp.elements[0].color = (rgb[0] * 0.55, rgb[1] * 0.55, rgb[2] * 0.55, 1)
    cr.color_ramp.elements[1].color = (min(1, rgb[0] * 1.2), min(1, rgb[1] * 1.2), min(1, rgb[2] * 1.2), 1)
    n.links.new(nz.outputs["Fac"], cr.inputs[0]); n.links.new(cr.outputs[0], p.inputs["Base Color"])
    return m


SUN = sphere_obj("sun", 64)
msun = bpy.data.materials.new("sun"); msun.use_nodes = True
sn = msun.node_tree; sn.nodes.clear()
so = node(sn, "ShaderNodeOutputMaterial"); SUN_E = node(sn, "ShaderNodeEmission")
stc = node(sn, "ShaderNodeTexCoord")
snz = node(sn, "ShaderNodeTexNoise"); snz.inputs["Scale"].default_value = 5.0; snz.inputs["Detail"].default_value = 12
svo = node(sn, "ShaderNodeTexVoronoi"); svo.inputs["Scale"].default_value = 16.0
sn.links.new(stc.outputs["Object"], snz.inputs["Vector"]); sn.links.new(stc.outputs["Object"], svo.inputs["Vector"])
smx = node(sn, "ShaderNodeMath", operation="MULTIPLY_ADD")
sn.links.new(snz.outputs["Fac"], smx.inputs[0]); smx.inputs[1].default_value = 0.75
sn.links.new(svo.outputs["Distance"], smx.inputs[2])
sramp = node(sn, "ShaderNodeValToRGB"); el = sramp.color_ramp.elements
el[0].position = 0.35; el[0].color = (0.35, 0.05, 0.01, 1)
el[1].position = 0.95; el[1].color = (1.0, 0.80, 0.42, 1)
e2 = el.new(0.62); e2.color = (1.0, 0.42, 0.07, 1)
sn.links.new(smx.outputs[0], sramp.inputs[0])
slw = node(sn, "ShaderNodeLayerWeight"); slw.inputs["Blend"].default_value = 0.35
slimb = node(sn, "ShaderNodeMath", operation="SUBTRACT"); slimb.inputs[0].default_value = 1.0
sn.links.new(slw.outputs["Facing"], slimb.inputs[1])
SUN_TINT = node(sn, "ShaderNodeRGB"); SUN_TINT.outputs[0].default_value = (1, 1, 1, 1)
sm1 = node(sn, "ShaderNodeVectorMath", operation="MULTIPLY")
sn.links.new(sramp.outputs["Color"], sm1.inputs[0]); sn.links.new(SUN_TINT.outputs[0], sm1.inputs[1])
sm2 = node(sn, "ShaderNodeVectorMath", operation="SCALE")
sn.links.new(sm1.outputs[0], sm2.inputs[0]); sn.links.new(slimb.outputs[0], sm2.inputs["Scale"])
sn.links.new(sm2.outputs[0], SUN_E.inputs["Color"]); sn.links.new(SUN_E.outputs[0], so.inputs["Surface"])
SUN.data.materials.append(msun)
SUN.visible_shadow = False
PLANETS = []
for i, p in enumerate(sim.PL):
    o = sphere_obj(p[0], 32); o.data.materials.append(planet_mat(p[0], p[4], i >= 4)); PLANETS.append(o)
bpy.ops.mesh.primitive_torus_add(major_radius=1.9, minor_radius=0.5, major_segments=96, minor_segments=8)
RING = bpy.context.active_object; RING.scale = (1, 1, 0.04)
mring, _ = emissive("ring", (0.9, 0.82, 0.62), 0.25); RING.data.materials.append(mring)
BH = sphere_obj("bh"); mbh, _ = emissive("bh", (0, 0, 0), 0.0); BH.data.materials.append(mbh)
bpy.ops.mesh.primitive_torus_add(major_radius=1.0, minor_radius=0.035, major_segments=128, minor_segments=12)
PRING = bpy.context.active_object; mpr, PR_E = emissive("pring", (1.0, 0.82, 0.55), 12.0); PRING.data.materials.append(mpr)
PRING.visible_shadow = False
# Earth (ocean/land/clouds, can turn molten), Theia, Moon
EARTH = sphere_obj("earth_t", 96)
me_ = bpy.data.materials.new("earth_t"); me_.use_nodes = True
en = me_.node_tree; en.nodes.clear()
eo = node(en, "ShaderNodeOutputMaterial"); ep = node(en, "ShaderNodeBsdfPrincipled"); ep.inputs["Roughness"].default_value = 0.55
etc = node(en, "ShaderNodeTexCoord")
enz = node(en, "ShaderNodeTexNoise"); enz.inputs["Scale"].default_value = 2.2; enz.inputs["Detail"].default_value = 9
en.links.new(etc.outputs["Object"], enz.inputs["Vector"])
eramp = node(en, "ShaderNodeValToRGB"); ee = eramp.color_ramp.elements
ee[0].position = 0.50; ee[0].color = (0.015, 0.06, 0.24, 1); ee[1].position = 0.60; ee[1].color = (0.30, 0.26, 0.14, 1)
e3 = ee.new(0.535); e3.color = (0.12, 0.22, 0.08, 1)
en.links.new(enz.outputs["Fac"], eramp.inputs[0])
ecl = node(en, "ShaderNodeTexNoise"); ecl.inputs["Scale"].default_value = 4.5; ecl.inputs["Detail"].default_value = 6
en.links.new(etc.outputs["Object"], ecl.inputs["Vector"])
ecr = node(en, "ShaderNodeMapRange"); ecr.inputs["From Min"].default_value = 0.52; ecr.inputs["From Max"].default_value = 0.7
en.links.new(ecl.outputs["Fac"], ecr.inputs["Value"])
emixc = node(en, "ShaderNodeMix", data_type="RGBA")
en.links.new(ecr.outputs[0], emixc.inputs[0]); en.links.new(eramp.outputs["Color"], emixc.inputs[6]); emixc.inputs[7].default_value = (0.9, 0.92, 0.95, 1)
en.links.new(emixc.outputs[2], ep.inputs["Base Color"])
lnz = node(en, "ShaderNodeTexNoise"); lnz.inputs["Scale"].default_value = 6.0; lnz.inputs["Detail"].default_value = 10
en.links.new(etc.outputs["Object"], lnz.inputs["Vector"])
lr = node(en, "ShaderNodeValToRGB"); le = lr.color_ramp.elements
le[0].position = 0.38; le[0].color = (0.08, 0.01, 0.0, 1); le[1].position = 0.75; le[1].color = (1.0, 0.85, 0.35, 1)
l3 = le.new(0.55); l3.color = (0.9, 0.22, 0.02, 1)
en.links.new(lnz.outputs["Fac"], lr.inputs[0])
lem = node(en, "ShaderNodeEmission"); lem.inputs["Strength"].default_value = 2.2; en.links.new(lr.outputs["Color"], lem.inputs["Color"])
MOLTEN = node(en, "ShaderNodeValue"); MOLTEN.outputs[0].default_value = 0.0
IMPN = node(en, "ShaderNodeCombineXYZ")
edot = node(en, "ShaderNodeVectorMath", operation="DOT_PRODUCT")
en.links.new(etc.outputs["Object"], edot.inputs[0]); en.links.new(IMPN.outputs[0], edot.inputs[1])
emr = node(en, "ShaderNodeMapRange"); emr.inputs["From Min"].default_value = 0.25; emr.inputs["From Max"].default_value = 0.92
en.links.new(edot.outputs["Value"], emr.inputs["Value"])
emul = node(en, "ShaderNodeMath", operation="MULTIPLY")
en.links.new(emr.outputs[0], emul.inputs[0]); en.links.new(MOLTEN.outputs[0], emul.inputs[1])
emx = node(en, "ShaderNodeMixShader")
en.links.new(emul.outputs[0], emx.inputs[0]); en.links.new(ep.outputs[0], emx.inputs[1]); en.links.new(lem.outputs[0], emx.inputs[2])
en.links.new(emx.outputs[0], eo.inputs["Surface"])
EARTH.data.materials.append(me_)
THEIA = sphere_obj("theia", 64); THEIA.data.materials.append(planet_mat("theia", (0.55, 0.45, 0.38), False))
MOON = sphere_obj("moon", 64); MOON.data.materials.append(planet_mat("moon", (0.62, 0.6, 0.58), False))
STAR = sphere_obj("tdestar", 24); mst, _ = emissive("tdestar", (1.0, 0.75, 0.45), 8.0); STAR.data.materials.append(mst)

# ---------------- lights
def light(name, typ, energy, color=(1, 1, 1)):
    ld = bpy.data.lights.new(name, typ); ld.energy = energy; ld.color = color
    o = bpy.data.objects.new(name, ld); sc.collection.objects.link(o); return o

KEY = light("key", "SUN", 1.1, (0.85, 0.9, 1.0)); KEY.data.angle = math.radians(25)
KEY.rotation_euler = (math.radians(38), 0, math.radians(-35))
RIM = light("rim", "SUN", 0.6, (0.7, 0.8, 1.0)); RIM.data.angle = math.radians(40)
RIM.rotation_euler = (math.radians(70), 0, math.radians(150))
SUNL = light("sunlight", "POINT", 0, (1.0, 0.72, 0.42)); SUNL.data.shadow_soft_size = 2.0
BHL = light("bhlight", "POINT", 0, (1.0, 0.7, 0.4)); BHL.data.shadow_soft_size = 3.0

CAMO = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(CAMO); sc.camera = CAMO
CAMO.data.sensor_fit = "VERTICAL"; CAMO.data.clip_start = 0.1; CAMO.data.clip_end = 5000

ALL = [SUN, RING, BH, PRING, STAR, EARTH, THEIA, MOON] + PLANETS
from mathutils import Vector


def set_cam(cam, dof=1.0):
    CAMO.data.dof.use_dof = dof > 0
    CAMO.data.dof.focus_distance = cam.dist
    CAMO.data.dof.aperture_fstop = (7.0 / cam.dist if cam.dist > 25 else 1.5) / max(dof, 1e-3)
    CAMO.location = Vector(cam.P)
    CAMO.rotation_mode = "QUATERNION"
    CAMO.rotation_quaternion = Vector(cam.F).to_track_quat("-Z", "Y")
    CAMO.data.angle_y = math.radians(cam.fov)


def set_sheet(hfun, E, spacing, grid_op, cam):
    X, Y = gx * E, gy * E
    Z = hfun(X, Y)
    co = np.stack([X, Y, Z], -1).reshape(-1, 3).astype(np.float32)
    me.vertices.foreach_set("co", co.ravel())
    uv = co[LOOP_V, :2]
    uvl.data.foreach_set("uv", uv.ravel())
    me.update()
    GRID_SC.outputs[0].default_value = 1.0 / spacing
    GRID_OP.outputs[0].default_value = grid_op
    FOG.inputs["From Min"].default_value = cam.dist * 1.1
    FOG.inputs["From Max"].default_value = cam.dist * 3.4


def set_points(pos, rad, col, b, strength):
    n = len(pos)
    P = np.zeros((NP, 3), np.float32); P[:, 2] = -9999
    R = np.zeros(NP, np.float32); Cc = np.zeros((NP, 4), np.float32)
    P[:n] = pos; R[:n] = rad; Cc[:n, :3] = col * b[:, None]; Cc[:, 3] = 1
    pm.vertices.foreach_set("co", P.ravel())
    pm.attributes["rad"].data.foreach_set("value", R)
    pm.attributes["col"].data.foreach_set("color", Cc.ravel())
    pm.update()
    DUST_S.outputs[0].default_value = strength


def hide_all():
    for o in ALL: o.hide_render = True
    SUNL.data.energy = 0; BHL.data.energy = 0
    KEY.data.energy = 1.1; KEY.data.color = (0.85, 0.9, 1.0)
    KEY.rotation_euler = (math.radians(38), 0, math.radians(-35))


# ================================================================ per-act scene setup
def setup_A(t):
    hide_all(); cam = sim.A_cam(t); set_cam(cam, 1.0 - 0.85 * sim.s1(29.0, 31.0, t))
    set_sheet(sim.A_height(t), 260 + 1600 * s1(29.0, 33.0, t), 6.0, 0.05 + 0.08 * s1(22, 27, t), cam)
    pos, rad, col, b = sim.A_particles(t)
    b = b * sim.ss(0.35, 0.8, np.linalg.norm(pos - cam.P[None], axis=1) / cam.dist)
    set_points(pos, rad, col, b, 3.2)
    for bd in sim.A_bodies(t):
        if bd["kind"] == "sun":
            SUN.hide_render = False; SUN.location = bd["pos"]; SUN.scale = (bd["r"],) * 3
            ign = bd["ign"]
            SUN_TINT.outputs[0].default_value = (1.0, lerp(0.42, 1.0, ign), lerp(0.30, 1.0, ign), 1)
            SUN_E.inputs["Strength"].default_value = lerp(2.0, 3.3, ign)
            SUNL.location = (bd["pos"][0], bd["pos"][1], bd["pos"][2] + 1.5)
            flash = 1 + 3 * (1 - s1(5.4, 7.5, t)) * ign
            SUNL.data.energy = lerp(120, 1300, ign) * flash
        else:
            o = PLANETS[bd["idx"]]; o.hide_render = False
            o.location = bd["pos"]; o.scale = (bd["r"],) * 3; o.rotation_euler = (0.4, 0, t * 0.3)
            if bd["name"] == "SATURN":
                RING.hide_render = False; RING.location = bd["pos"]
                RING.scale = (bd["r"], bd["r"], bd["r"] * 0.04); RING.rotation_euler = (0.45, 0.1, 0)
    return cam


def setup_B(t):
    hide_all(); cam = sim.B_cam(t); set_cam(cam, 0.0)
    set_sheet(sim.B_h, 900, 22.0, 0.22, cam)
    pos, rad, col, b = sim.B_particles(t)
    dc = np.linalg.norm(pos - cam.P[None], axis=1)
    b = b * sim.ss(45.0, 150.0, dc)         # no huge blurry blobs right in front of the lens
    set_points(pos, rad, col, b, 3.0)
    return cam


def setup_C(t):
    hide_all(); cam = sim.C_cam(t); set_cam(cam, 0.0)
    set_sheet(sim.C_h, 220, 2.2, 0.35, cam)
    pos, rad, col, b, _ = sim.C_particles(t)
    kind, d = sim.C_tde(t)
    if kind == "star":
        STAR.hide_render = not (t > 52.0); STAR.location = d; STAR.scale = (0.55,) * 3
    else:
        P, fade = d
        pos = np.concatenate([pos, P])
        rad = np.concatenate([rad, np.full(len(P), 0.03)])
        col = np.concatenate([col, np.tile([[1.0, 0.62, 0.3]], (len(P), 1))])
        b = np.concatenate([b, np.full(len(P), 0.7 * fade)])
    sx, sy, sz = cam.proj(pos)
    bx, by, bz = cam.proj(np.array([0, 0, sim.ZBH]))
    rb = cam.f * 2.5 / bz
    b = b * ~((np.hypot(sx - bx, sy - by) < rb) & (sz < bz + 1.0))
    set_points(pos, rad, col, b, 2.6)
    zc = sim.ZBH
    BH.hide_render = False; BH.location = (0, 0, zc); BH.scale = (2.4,) * 3
    PRING.hide_render = False; PRING.location = (0, 0, zc); PRING.scale = (2.75,) * 3
    PRING.rotation_mode = "QUATERNION"; PRING.rotation_quaternion = Vector(cam.F).to_track_quat("Z", "Y")
    BHL.location = (0, 0, zc + 4); BHL.data.energy = 700
    return cam


SUNDIR = np.array([-0.82, 0.52, 0.22]); SUNDIR = SUNDIR / np.linalg.norm(SUNDIR)
BGD = np.random.default_rng(9)
BG_N = 6000
BG_R = 5 + BGD.gamma(2.0, 9.0, BG_N); BG_A = BGD.uniform(0, 2 * np.pi, BG_N)
BG_B = BGD.uniform(0.1, 1, BG_N) ** 3 * 0.3; BG_RAD = BGD.uniform(0.012, 0.035, BG_N)


def setup_T(t):
    hide_all(); cam = sim.T_cam(t); set_cam(cam, 0.35 if t > sim.T_IMP else 1.0)
    set_sheet(lambda X, Y: sim.T_h(X, Y, t), 140, 1.6, 0.10, cam)
    KEY.data.energy = 3.0; KEY.data.color = (1.0, 0.9, 0.78)
    KEY.rotation_mode = "QUATERNION"; KEY.rotation_quaternion = Vector(-SUNDIR).to_track_quat("-Z", "Y")
    a = BG_A + 0.05 * (t - sim.T_IN)
    X, Y = BG_R * np.cos(a), BG_R * np.sin(a)
    pos = np.stack([X, Y, sim.T_h(X, Y, t) + 0.1], -1); rad = BG_RAD; col = np.tile([[0.85, 0.9, 1.0]], (BG_N, 1)); b = BG_B
    d = sim.T_debris(t)
    if d is not None:
        P, R, Cc, Bb = d
        pos = np.concatenate([pos, P]); rad = np.concatenate([rad, R]); col = np.concatenate([col, Cc]); b = np.concatenate([b, Bb])
    set_points(pos, rad, col, b, 0.45)
    EARTH.hide_render = False; EARTH.location = (0, 0, sim.ZE); EARTH.scale = (sim.RE,) * 3
    EARTH.rotation_euler = (0.41, 0, 0.25 * t)
    MOLTEN.outputs[0].default_value = sim.T_molten(t)
    ipn = sim.theia_pos(sim.T_IMP - 1e-3); ipn = ipn / np.linalg.norm(ipn)
    # impact normal in Earth's rotating object frame
    from mathutils import Matrix
    inv = EARTH.rotation_euler.to_matrix().inverted()
    v = inv @ Vector(ipn)
    IMPN.inputs[0].default_value, IMPN.inputs[1].default_value, IMPN.inputs[2].default_value = v.x, v.y, v.z
    if t < sim.T_IMP:
        THEIA.hide_render = False; THEIA.location = Vector(sim.theia_pos(t)); THEIA.scale = (sim.RT,) * 3
    g, mp = sim.T_moon(t)
    if g > 0.02:
        MOON.hide_render = False; MOON.location = Vector(mp); MOON.scale = (0.3 * g ** 0.6,) * 3
    return cam


SETUP = {"A": setup_A, "B": setup_B, "C": setup_C, "T": setup_T}

# ================================================================ 2D post
def load_font_faces():
    pass


def to_cairo(img3):
    a = cv2.cvtColor(img3, cv2.COLOR_BGR2BGRA)
    surf = cairo.ImageSurface.create_for_data(a, cairo.FORMAT_ARGB32, W, H, W * 4)
    return a, surf, cairo.Context(surf)


K = SCALE


def text(ctx, s, x, y, size, a=1.0, bold=True, track=0.0, align="c", rgb=(1, 1, 1), shadow=True):
    if a <= 0.01: return
    ctx.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(size)
    widths = [ctx.text_extents(ch)[4] for ch in s]
    tw = sum(widths) + track * size * (len(s) - 1)
    x0 = x - tw / 2 if align == "c" else x
    for off, k in ((1, 0.6), (0, 1)) if shadow else ((0, 1),):
        cx = x0
        for ch, w in zip(s, widths):
            ctx.move_to(cx + off * 2 * K, y + off * 3 * K)
            if off: ctx.set_source_rgba(0.0, 0.01, 0.03, a * k)
            else: ctx.set_source_rgba(*rgb, a)
            ctx.show_text(ch); cx += w + track * size
    return tw


PLACED = []


def label(ctx, s, x, y, a, rgb=(1, 1, 1)):
    if a <= 0.01 or not (-50 < x < W + 50 and -50 < y < H + 50): return
    ctx.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD); ctx.set_font_size(30 * K)
    tw = ctx.text_extents(s)[4] + 0.06 * 30 * K * len(s)
    lx = x + 22 * K if x + 22 * K + tw < W - 24 * K else x - 22 * K - tw
    ly = y - 14 * K; hgt = 34 * K
    for _ in range(6):
        hit = [p for p in PLACED if lx < p[2] and lx + tw > p[0] and ly - hgt < p[3] and ly > p[1]]
        if not hit: break
        ly = max(p[3] for p in hit) + hgt + 4 * K
    else:
        return
    PLACED.append((lx, ly - hgt, lx + tw, ly))
    text(ctx, s, lx, ly, 30 * K, a, True, 0.06, "l", rgb)


def glowdot(ctx, x, y, r, rgb, a):
    g = cairo.RadialGradient(x, y, 0, x, y, r)
    g.add_color_stop_rgba(0, *rgb, a); g.add_color_stop_rgba(0.3, *rgb, a * 0.3); g.add_color_stop_rgba(1, *rgb, 0)
    ctx.set_operator(cairo.OPERATOR_ADD); ctx.set_source(g); ctx.arc(x, y, r, 0, 2 * math.pi); ctx.fill()
    ctx.set_operator(cairo.OPERATOR_OVER)


def trail(ctx, cam, P, rgb, a, width=4.0, head=True):
    if a <= 0.01: return
    sx, sy, z = cam.proj(P); sx, sy = sx * K / 1.0, sy * K / 1.0
    n = len(sx)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    for i in range(1, n):
        if z[i] < 0.5 or z[i - 1] < 0.5: continue
        f = i / (n - 1)
        ctx.set_source_rgba(*rgb, a * f ** 1.6); ctx.set_line_width((1 + width * f) * K)
        ctx.move_to(sx[i - 1], sy[i - 1]); ctx.line_to(sx[i], sy[i]); ctx.stroke()
    if head and z[-1] > 0.5:
        glowdot(ctx, sx[-1], sy[-1], 26 * K, rgb, a)
        ctx.set_source_rgba(1, 1, 1, a); ctx.arc(sx[-1], sy[-1], 4.5 * K, 0, 2 * math.pi); ctx.fill()


def overlay_act(ctx, name, t, cam, a):
    # cam projects in 1080x1920 space; scale to output with K
    P = lambda X: tuple(v * K if i < 2 else v for i, v in enumerate(cam.proj(np.array(X))))
    PLACED.clear()
    if name == "A":
        L = sim.A_labels(t)
        for bd in sim.A_bodies(t):
            x, y, z = P(bd["pos"])
            if z < 1: continue
            r = cam.f * bd["r"] / z * K
            if bd["kind"] == "sun":
                ig = bd["ign"]
                glowdot(ctx, x, y, r * lerp(2.6, 5.5, ig), (1.0, lerp(0.35, 0.62, ig), lerp(0.15, 0.25, ig)), a * lerp(0.35, 0.55, ig))
                ctx.set_operator(cairo.OPERATOR_ADD)
                ctx.set_source_rgba(1.0, 0.7, 0.4, a * 0.22 * (0.5 + 0.5 * ig)); ctx.set_line_width(3 * K)
                ctx.save(); ctx.translate(x, y + r * 0.85); ctx.scale(1, 0.28); ctx.arc(0, 0, r * 1.25, 0, 2 * math.pi); ctx.restore(); ctx.stroke()
                ctx.set_operator(cairo.OPERATOR_OVER)
            label(ctx, bd["name"], x + r * 0.5, y - r * 0.6, a * L.get(bd["name"], 0))
        oa = a * s1(22.6, 24.0, t) * (1 - s1(29.0, 30.5, t))
        if oa > 0.01:
            th = np.linspace(0, 2 * np.pi, 160); h = sim.A_height(t)
            for i, p in enumerate(sim.PL):
                X, Y = p[1] * np.cos(th), p[1] * np.sin(th)
                sx, sy, z = cam.proj(np.stack([X, Y, h(X, Y) + 0.2], -1))
                ctx.set_source_rgba(0.55, 0.72, 1.0, oa * 0.55); ctx.set_line_width(2.2 * K)
                ctx.move_to(sx[0] * K, sy[0] * K)
                for j in range(1, len(sx)): ctx.line_to(sx[j] * K, sy[j] * K)
                ctx.stroke()
            # "falling" arrows: short bright arcs ahead of the planets
            for i, p in enumerate(sim.PL[4:], start=4):
                a0 = p[5] + sim.omega(p[1]) * sim.tau(t)
                ang = np.linspace(a0 - 0.5, a0, 24)
                X, Y = p[1] * np.cos(ang), p[1] * np.sin(ang)
                trail(ctx, cam, np.stack([X, Y, h(X, Y) + 0.3], -1), (1.0, 0.95, 0.85), oa * 0.9, 3.0, False)
        ya = a * s1(31.6, 32.2, t)
    elif name == "B":
        p = sim.B_yah(t); x, y, z = P(p)
        la = a * s1(33.2, 33.8, t) * (1 - s1(36.6, 37.2, t))
        if la > 0.01 and z > 1:
            ctx.set_source_rgba(1, 1, 1, la); ctx.set_line_width(3 * K); ctx.arc(x, y, 10 * K, 0, 2 * math.pi); ctx.stroke()
            label(ctx, "YOU ARE HERE", x + 4 * K, y, la)
        tr = sim.B_trails(t)
        for kind, pts, al in tr:
            rgb = (0.92, 0.96, 1.0) if kind == "obs" else (1.0, 0.62, 0.28)
            trail(ctx, cam, pts, rgb, a * al, 5.0)
        if tr:
            obs = [pts for k, pts, al in tr if k == "obs"]; pred = [pts for k, pts, al in tr if k == "pred"]
            x, y, z = P(obs[-1][-1]); label(ctx, "MEASURED", x, y - 30 * K, a * tr[0][2])
            x, y, z = P(pred[-1][-1]); label(ctx, "PREDICTED", x, y + 62 * K, a * tr[1][2], (1.0, 0.7, 0.4))
    elif name == "T":
        sp = cam.P + SUNDIR * 400; sx, sy, sz = P(sp)
        if sz > 1: glowdot(ctx, sx, sy, 520 * K, (1.0, 0.78, 0.45), a * 0.55)
        x, y, z = P((0, 0, sim.ZE)); r = cam.f * sim.RE / z * K
        label(ctx, "EARTH", x + r * 0.7, y - r * 0.7, a * s1(22.2, 22.8, t) * (1 - s1(28.0, 28.6, t)))
        if t < sim.T_IMP:
            th = sim.theia_pos(t); tx, ty, tz = P(th)
            pts = np.array([sim.theia_pos(t - k * 0.04) for k in range(25)][::-1])
            trail(ctx, cam, pts, (1.0, 0.85, 0.7), a * 0.35, 3.0, False)
            label(ctx, "THEIA", tx, ty, a * s1(22.4, 23.0, t) * (1 - s1(24.0, 24.3, t)))
        else:
            k = t - sim.T_IMP
            ip = sim.theia_pos(sim.T_IMP - 1e-3); ip = ip / np.linalg.norm(ip) * sim.RE
            ix, iy, iz = P(ip)
            glowdot(ctx, ix, iy, (90 + 260 * min(k, 1.2)) * K, (1.0, 0.65, 0.3), a * math.exp(-k / 0.5) * 0.95)
            glowdot(ctx, x, y, r * 2.4, (1.0, 0.45, 0.15), a * 0.5 * sim.T_molten(t))
        g, mp = sim.T_moon(t)
        mx, my, mz = P(mp)
        label(ctx, "MOON", mx, my, a * s1(sim.T_IMP + 3.6, sim.T_IMP + 4.2, t))
    else:
        zc = sim.ZBH
        x, y, z = P((0, 0, zc))
        r = cam.f * 2.4 / z * K
        sa = a * s1(48.6, 49.6, t)
        for pts in sim.C_sstars(t):
            trail(ctx, cam, pts, (0.86, 0.93, 1.0), sa * 0.95, 4.0)
        label(ctx, "SAGITTARIUS A*", x + r * 0.8, y - r * 1.2, a * s1(49.0, 49.6, t) * (1 - s1(53.0, 53.6, t)))
        kind, d = sim.C_tde(t)
        if kind == "star":
            sx, sy, sz = P(d)
            sa2 = a * s1(52.3, 52.9, t)
            if sz > 1: glowdot(ctx, sx, sy, 60 * K, (1.0, 0.72, 0.4), sa2 * 0.9)
            label(ctx, "STAR", sx, sy, sa2 * (1 - s1(54.2, 54.6, t)))
        bloom = a * (0.5 + 0.5 * s1(55, 57, t))
        glowdot(ctx, x, y, r * 4.2, (1.0, 0.72, 0.42), bloom * 0.45)


def captions(ctx, t):
    text(ctx, "CURVATURE", W / 2, 150 * K, 24 * K, 0.8, False, 0.42, shadow=False)
    ctx.set_source_rgba(1, 1, 1, 0.35); ctx.rectangle(W / 2 - 22 * K, 172 * K, 44 * K, 2 * K); ctx.fill()
    for t0, t1, ti, su in sim.CAPS_V:
        if t0 - 0.1 < t < t1 + 0.1:
            a = s1(t0, t0 + 0.45, t) * (1 - s1(t1 - 0.45, t1, t)) if t1 < sim.DUR - 0.1 else s1(t0, t0 + 0.45, t)
            dy = (1 - s1(t0, t0 + 0.5, t)) * 16 * K
            ctx.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD); ctx.set_font_size(58 * K)
            fs = min(58 * K, 58 * K * (W - 150 * K) / ctx.text_extents(ti)[4])
            text(ctx, ti, W / 2, 292 * K + dy, fs, a, True, 0.02)
            if su:
                ctx.set_font_size(27 * K); ctx.select_font_face("Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
                fs2 = min(27 * K, 27 * K * (W - 120 * K) / (ctx.text_extents(su)[4] * 1.1))
                text(ctx, su, W / 2, 346 * K + dy, fs2, a * 0.88 * s1(t0 + 0.25, t0 + 0.8, t), False, 0.07)


yy = np.linspace(-1, 1, H, dtype=np.float32)[:, None]; xx = np.linspace(-1, 1, W, dtype=np.float32)[None, :]
VIG = (1 - 0.42 * np.clip(xx ** 2 * 0.8 + yy ** 2 * 0.5 - 0.12, 0, 1))[..., None]
TOPSHADE = (1 - 0.45 * np.clip(1 - (yy + 1) / 0.55, 0, 1))[..., None]   # darker band behind captions
rng2 = np.random.default_rng(5)


def post(img, t):
    f = cv2.GaussianBlur(img, (0, 0), 0.55 * K + 0.25).astype(np.float32)
    br = np.clip(f - 200, 0, None)
    small = cv2.resize(br, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(small, (0, 0), 6 * K * 4 / 4) * 1.1 + cv2.GaussianBlur(small, (0, 0), 20 * K) * 0.9
    f += cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)
    f *= VIG * TOPSHADE
    f += rng2.normal(0, 2.2, (H, W, 1)).astype(np.float32)
    return np.clip(f, 0, 255).astype(np.uint8)


def render_act(name, t, tmp):
    cam = SETUP[name](t)
    sc.render.filepath = tmp
    bpy.ops.render.render(write_still=True)
    return cv2.imread(tmp), cam


def frame(fi):
    t = fi / sim.FPS
    acc = None
    for j, (name, lt, w) in enumerate(sim.story(t)):
        img, cam = render_act(name, lt, os.path.join(OUT, f"_tmp_{name}{j}.png"))
        img = post(img, lt)
        a, surf, ctx = to_cairo(img); overlay_act(ctx, name, lt, cam, 1.0); surf.flush()
        layer = a[..., :3].astype(np.float32) * w
        acc = layer if acc is None else acc + layer
    acc *= 1 - 0.9 * s1(sim.DUR - 1.0, sim.DUR, t)
    img = np.clip(acc, 0, 255).astype(np.uint8)
    a, surf, ctx = to_cairo(img); captions(ctx, t); surf.flush()
    return np.ascontiguousarray(a[..., :3])


if __name__ == "__main__":
    step = int(os.environ.get("STEP", "1"))
    for fi in range(START, END, step):
        t0 = time.time()
        out = frame(fi)
        cv2.imwrite(os.path.join(OUT, f"f{fi:05d}.png"), out)
        print(f"frame {fi} {time.time() - t0:.1f}s", flush=True)
