#!/usr/bin/env python3
"""Render real 3D protein complex structures from CIF files using headless PyMOL."""
import os
from pathlib import Path
import pymol
from pymol import cmd

SCRIPT_DIR = Path(__file__).resolve().parent
BASE = str(SCRIPT_DIR.parent / "02_原始数据" / "06_case_studies" / "structures")
OUT = str(SCRIPT_DIR / "structures")
os.makedirs(OUT, exist_ok=True)


def setup_style():
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 0)
    cmd.set("antialias", 2)
    cmd.set("orthoscopic", 1)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_loop_radius", 0.25)
    cmd.set("cartoon_oval_length", 1.15)
    cmd.set("cartoon_oval_width", 0.28)
    cmd.set("cartoon_rect_length", 1.25)
    cmd.set("cartoon_rect_width", 0.30)
    cmd.set("ray_shadows", 0)
    cmd.set("spec_reflect", 0.18)
    cmd.set("spec_power", 40)
    cmd.set("ambient", 0.45)
    cmd.set("direct", 0.55)
    cmd.set("light_count", 2)
    cmd.set("depth_cue", 0)
    cmd.set("ray_trace_mode", 1)  # crisp publication outline
    cmd.set("ray_trace_color", "gray30")
    cmd.set("ray_trace_gain", 0.08)


def orient_interface(obj, ch1="A", ch2="B"):
    cmd.orient(obj)
    # Rotate slightly so interface between ch1 and ch2 is clearly visible
    cmd.select("iface1", f"{obj} and chain {ch1} within 6.0 of ({obj} and chain {ch2})")
    cmd.select("iface2", f"{obj} and chain {ch2} within 6.0 of ({obj} and chain {ch1})")
    cmd.zoom(obj, buffer=2.5)


def render_fig1b_vhh():
    cmd.reinitialize()
    setup_style()
    cmd.load(f"{BASE}/case03_abg_PD-L1.cif", "m")
    cmd.hide("everything")
    cmd.show("cartoon", "m")
    # Chain A: VHH (127 aa), Chain B: PD-L1 (220 aa) -> show VHH + local binding domain
    cmd.set_color("teal_vhh", [0.16, 0.52, 0.58])
    cmd.set_color("coral_cdr", [0.88, 0.34, 0.35])
    cmd.set_color("gray_tgt", [0.76, 0.80, 0.85])
    cmd.color("teal_vhh", "m and chain A")
    cmd.color("gray_tgt", "m and chain B")
    # Highlight CDR3 / interface loop on chain A (residues 95-118)
    cmd.color("coral_cdr", "m and chain A and resi 95-118")
    cmd.set("cartoon_transparency", 0.35, "m and chain B")
    cmd.orient("m and chain A")
    cmd.turn("y", 25)
    cmd.turn("x", -15)
    cmd.zoom("m and (chain A or (chain B within 12 of chain A))", buffer=2.0)
    cmd.ray(900, 900)
    cmd.png(f"{OUT}/fig1b_abg_vhh.png", dpi=300)


def render_fig1c_complex():
    cmd.reinitialize()
    setup_style()
    cmd.load(f"{BASE}/case04_benchbench_FGF1.cif", "m")
    cmd.hide("everything")
    cmd.show("cartoon", "m")
    # Chain A: VHH binder (top, teal); Chain B: FGF1 target (bottom, warm gold/amber)
    cmd.set_color("teal_binder", [0.13, 0.52, 0.56])
    cmd.set_color("gold_target", [0.85, 0.62, 0.22])
    cmd.color("teal_binder", "m and chain A")
    cmd.color("gold_target", "m and chain B")
    # Put chain A on top, chain B on bottom
    cmd.orient("m")
    cmd.turn("z", -90)
    cmd.turn("y", 20)
    cmd.turn("x", 10)
    cmd.zoom("m", buffer=2.5)
    cmd.ray(1200, 1200)
    cmd.png(f"{OUT}/fig1c_complex.png", dpi=300)


def render_fig4a_meso():
    cmd.reinitialize()
    setup_style()
    cmd.load(f"{BASE}/case04_benchbench_FGF1.cif", "m")
    cmd.hide("everything")
    cmd.show("cartoon", "m")
    cmd.set_color("teal_a", [0.15, 0.58, 0.62])
    cmd.set_color("slate_b", [0.42, 0.58, 0.68])
    cmd.color("teal_a", "m and chain A")
    cmd.color("slate_b", "m and chain B")
    # Show key interface residues as sticks
    cmd.select("if_sticks", "byres (m and chain A within 3.8 of (m and chain B))")
    cmd.show("sticks", "if_sticks and not name C+N+O")
    cmd.set("stick_radius", 0.16)
    cmd.util.cnc("if_sticks")
    cmd.orient("m")
    cmd.turn("y", 30)
    cmd.zoom("m", buffer=2.0)
    cmd.ray(900, 900)
    cmd.png(f"{OUT}/fig4a_meso.png", dpi=300)


def render_fig4e_vhh():
    cmd.reinitialize()
    setup_style()
    cmd.load(f"{BASE}/case04_benchbench_FGF1.cif", "m")
    cmd.hide("everything")
    cmd.show("cartoon", "m")
    cmd.set_color("vhh_slate", [0.48, 0.58, 0.68])
    cmd.set_color("tgt_gray", [0.64, 0.70, 0.76])
    cmd.set_color("cdr_gold", [0.90, 0.62, 0.18])
    cmd.set_color("cdr_teal", [0.18, 0.62, 0.58])
    cmd.color("vhh_slate", "m and chain A")
    cmd.color("tgt_gray", "m and chain B")
    # Highlight interface CDR3 loop on chain A
    cmd.select("cdr3", "m and chain A and resi 96-116")
    cmd.color("cdr_teal", "cdr3")
    cmd.select("cdr_sticks", "byres (cdr3 within 4.5 of (m and chain B))")
    cmd.show("sticks", "cdr_sticks and not name C+N+O")
    cmd.color("cdr_gold", "cdr_sticks and elem C")
    cmd.set("stick_radius", 0.18)
    cmd.orient("m")
    cmd.turn("y", -25)
    cmd.turn("x", 15)
    cmd.zoom("m", buffer=2.2)
    cmd.ray(1000, 1000)
    cmd.png(f"{OUT}/fig4e_vhh_p4.png", dpi=300)


def render_fig5d_scorpion():
    cmd.reinitialize()
    setup_style()
    cmd.load(f"{BASE}/case01_scorpion_Cn2.cif", "m")
    cmd.hide("everything")
    cmd.show("cartoon", "m")
    # Chain B: 66 aa short scorpion toxin (warm orange, top); Chain A: 118 aa binder (teal, bottom)
    cmd.set_color("scorp_orange", [0.89, 0.52, 0.20])
    cmd.set_color("bind_teal", [0.16, 0.56, 0.58])
    cmd.color("scorp_orange", "m and chain B")
    cmd.color("bind_teal", "m and chain A")
    # Show interface hotspot sticks
    cmd.select("hot_b", "byres (m and chain B within 3.6 of (m and chain A))")
    cmd.show("sticks", "hot_b and not name C+N+O")
    cmd.set("stick_radius", 0.15)
    cmd.orient("m")
    cmd.turn("z", 90)
    cmd.turn("y", 25)
    cmd.zoom("m", buffer=2.2)
    cmd.ray(1000, 1000)
    cmd.png(f"{OUT}/fig5d_scorpion.png", dpi=300)


def render_fig5e_vhh():
    cmd.reinitialize()
    setup_style()
    cmd.load(f"{BASE}/case04_benchbench_FGF1.cif", "m")
    cmd.hide("everything")
    cmd.show("cartoon", "m")
    # Chain A: VHH (warm orange, top-left) with CDR3 loop in magenta/rose; Chain B: FGF1 target (teal, bottom-right)
    cmd.set_color("vhh_orange", [0.90, 0.54, 0.22])
    cmd.set_color("cdr_rose", [0.78, 0.26, 0.48])
    cmd.set_color("tgt_teal", [0.16, 0.56, 0.58])
    cmd.color("vhh_orange", "m and chain A")
    cmd.color("cdr_rose", "m and chain A and resi 96-116")
    cmd.color("tgt_teal", "m and chain B")
    cmd.select("cdr_if", "byres (m and chain A and resi 96-116 within 4.5 of (m and chain B))")
    cmd.show("sticks", "cdr_if and not name C+N+O")
    cmd.set("stick_radius", 0.16)
    cmd.orient("m")
    cmd.turn("z", -135)
    cmd.turn("y", -20)
    cmd.zoom("m", buffer=2.2)
    cmd.ray(1000, 1000)
    cmd.png(f"{OUT}/fig5e_vhh.png", dpi=300)


if __name__ == "__main__":
    pymol.finish_launching(["pymol", "-cq"])
    render_fig1b_vhh()
    render_fig1c_complex()
    render_fig4a_meso()
    render_fig4e_vhh()
    render_fig5d_scorpion()
    render_fig5e_vhh()
    print("All 6 PyMOL structures rendered successfully!")
