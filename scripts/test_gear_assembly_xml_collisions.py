from pathlib import Path
from xml.etree import ElementTree


ROOT = Path(__file__).resolve().parents[1]
XML_PATH = ROOT / "dexjoco/dexjoco/sim/envs/xmls/gear_assembly_objects.xml"

GEAR_BODIES = ("small_gear", "industreal_round_peg_8mm", "large_gear")
TEETH = {"small_gear": 20, "industreal_round_peg_8mm": 40, "large_gear": 60}


def _root():
    return ElementTree.parse(XML_PATH).getroot()


def _body(name):
    for body in _root().findall(".//body"):
        if body.attrib.get("name") == name:
            return body
    raise AssertionError(f"body {name} not found")


def _is_collider(geom):
    return geom.attrib.get("contype") != "0" or geom.attrib.get("conaffinity") != "0"


def test_visual_meshes_are_not_colliders():
    # A mesh geom left as a collider is convexified by MuJoCo, so the gear would
    # collide as a solid disc and swallow the tooth profile.
    for name in GEAR_BODIES:
        visual = [g for g in _body(name).findall("geom")
                  if (g.attrib.get("mesh") or "").endswith("_visual")]
        assert visual, f"{name} has no visual mesh geom"
        for g in visual:
            assert not _is_collider(g), f"{name} visual mesh must be contype/conaffinity 0"


def test_per_tooth_collision_meshes_present_and_active():
    # Collision is a set of convex per-tooth prisms (+ a hub ring), all active.
    for name in GEAR_BODIES:
        teeth = [g for g in _body(name).findall("geom")
                 if "_tooth_" in (g.attrib.get("mesh") or "")]
        hub = [g for g in _body(name).findall("geom")
               if "_hub_" in (g.attrib.get("mesh") or "")]
        assert len(teeth) == TEETH[name], f"{name}: expected {TEETH[name]} tooth geoms, got {len(teeth)}"
        assert hub, f"{name}: no hub-ring collision geoms"
        for g in teeth + hub:
            assert _is_collider(g), f"{name}: collision mesh {g.attrib.get('mesh')} is inactive"


def test_no_box_proxies_or_simplified_cylinder_remain():
    # The old fat box proxies and the inert simplified cylinder are fully replaced.
    for name in GEAR_BODIES:
        body = _body(name)
        assert not [g for g in body.findall("geom") if g.attrib.get("type") == "box"], \
            f"{name} still has box proxy geoms"
    assert _body("industreal_round_peg_8mm").find(
        "geom[@name='industreal_round_peg_8mm_collision']") is None, \
        "obsolete simplified cylinder still present"


def test_gears_are_centred_on_their_base_pegs():
    base = _body("industreal_tray_insert_round_peg_8mm")
    base_x = float(base.attrib["pos"].split()[0])
    pegs = {
        geom.attrib["name"]: float(geom.attrib["pos"].split()[0])
        for geom in base.findall("geom")
        if (geom.attrib.get("name") or "").startswith("gear_base_peg_collision_")
    }
    expected = {
        "small_gear": base_x + pegs["gear_base_peg_collision_0"],
        "large_gear": base_x + pegs["gear_base_peg_collision_2"],
    }
    for name, want in expected.items():
        got = float(_body(name).attrib["pos"].split()[0])
        assert abs(got - want) < 1e-9, f"{name} x={got} is off its peg axis {want}"


if __name__ == "__main__":
    test_visual_meshes_are_not_colliders()
    test_per_tooth_collision_meshes_present_and_active()
    test_no_box_proxies_or_simplified_cylinder_remain()
    test_gears_are_centred_on_their_base_pegs()
    print("all gear collision XML tests passed")
