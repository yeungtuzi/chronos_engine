SCENE_SCALE = [1.0, 1.0, 1.0]
REC709_TO_EGAMUT = [
    [0.48528467, 0.39294312, 0.13389264],
    [-0.01440257, 0.87797352, 0.1246174],
    [0.05365906, 0.18620107, 0.7004202],
]
EGAMUT_TO_REC709 = [
    [5.60052552, -3.2398523, -0.99462634],
    [-2.51022246, 2.92420467, 0.42390098],
    [0.31642083, -0.24763609, 0.86946014],
]
#!/usr/bin/env python3
"""gen_look_luts.py — 把离线成片的显示变换（Blender OCIO）烘焙成 vk_pt_demo 可移植的 LUT/参数表。

背景
----
离线成片（work/final_4k.blend）的观感 = AgX view transform + look "AgX - Medium High Contrast"
+ 曝光 -2.0 EV（烘进 blend）+ 编码端 `--gain 1:0.91:1`。实时 demo 需要在 CPU 与 Vulkan
两条后端上复刻同一结果，因此把这些 OCIO 变换的 *参数与 LUT* 固化进资产目录：

输出（<out-dir>，默认 assets/pipedream/）
---------------------------------------
  look.json         参数 + LUT 引用（view_transform / look / exposure_ev / encode_gain / shaper ...）
  look_agx_srgb.cube   LUT_3D_SIZE 见 --agx-size（默认 57），内容 = OCIO `AgX Base sRGB` 的
                       formation LUT（AgX_Base_sRGB.cube），逐条拷贝、不改数值 —— AgX 的
                       inset/outset/曲线全在该 LUT 内。
  look_l0-85_1-011.spi1d / look_l0-70_1-03.spi1d
                       "AgX - Medium High Contrast" 用到的两条 Filmic 对比度曲线（逐条拷贝）。

运行时链（shared/look.hpp 与 post shader 一致）
----------------------------------------------
  scene-linear Rec.709
    -> exposure  x * 2^exposure_ev
    -> Rec.709 -> E-gamut（OCIO 用 Linear FilmLight E-Gamut）       [矩阵见 look.json]
    -> log2 shaper（AllocationTransform lg2, shaper.min..max）
    -> AgX 3D LUT（look_agx_srgb.cube）
    -> pow 1/2.4（AgX Base sRGB 内部为 power 2.4）
    -> Linear Rec.709 -> sRGB 编码（transfer），输出显示参考 sRGB（0..1）
    -> encode_gain（成片编码端 G 增益）

look 的插入点
-------------
OCIO 的 look 在 display 侧按 `--view` 的 display 优先级插入：对 sRGB display 取
`AgX - Medium High Contrast`，处理空间为 **AgX Log** —— 即 LUT 的输入（E-gamut log2，值是
Reinhard-2005 亮度（“Luminance Compensation”）+ inset 之后的标量）。因此转换到 display 视角即：
  AgX Log --(Medium High Contrast)--> AgX Log' --(AgX Base sRGB display)--> sRGB
本脚本不猜测 look 与 view 的顺序，而是把两条曲线作为参数交出，运行时按上述链执行；
`--check` 用 Blender/OCIO 对拍，见 tools/check_look.py。

用法
----
  python3 tools/gen_look_luts.py                 # 用 Blender 自带 OCIO config
  python3 tools/gen_look_luts.py --ocio /path/config.ocio --out-dir assets/look
"""

import argparse
import glob
import json
import os
import shutil
import sys


def _default_blender_cm() -> str:
    env_dir = os.environ.get("BLENDER_OCIO_DIR", "").strip()
    if env_dir and os.path.isdir(env_dir):
        return env_dir
    blender_bin = shutil.which("blender")
    if blender_bin:
        base = os.path.dirname(os.path.realpath(blender_bin))
        hits = sorted(glob.glob(os.path.join(base, "*", "datafiles", "colormanagement")))
        if hits:
            return hits[-1]
    return ""


AGX_DEFAULT = _default_blender_cm()
SHAPER = (-12.47393, 12.5260688117)
LOOK = "AgX - Medium High Contrast"
# OCIO config.ocio：look "Medium High Contrast"（Filmic Log 空间的两条曲线）在 AgX display 优先级下
# 被映射到 AgX Log 空间执行；插值取相邻两档对比度 LUT 以求与 OCIO 的 0.85 档一致。
LOOK_LUT_HI = ("filmic_to_0-85_1-011.spi1d", "filmic/filmic_to_0-85_1-011.spi1d")
LOOK_LUT_LO = ("filmic_to_0-70_1-03.spi1d", "filmic/filmic_to_0-70_1-03.spi1d")
AGX_CUBE = ("AgX_Base_sRGB.cube", "luts/AgX_Base_sRGB.cube")
# OCIO config.ocio：display "sRGB" 的 from_reference 首步 "Linear CIE-XYZ E -> Linear FilmLight E-Gamut"
# 与 RGB_to_XYZ 共用；这里固化 Rec.709 <-> E-Gamut 的 3x3（行主序，由 config 的矩阵相乘得到，
# tools/check_look.py 会复核与本表一致）。
REC709_TO_EGAMUT = None
EGAMUT_TO_REC709 = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ocio", default=os.environ.get("OCIO", AGX_DEFAULT),
                    help="Blender colormanagement 目录或 config.ocio 路径")
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "..", "assets", "look"))
    ap.add_argument("--agx-cube-source", default=AGX_DEFAULT,
                    help="AgX_Base_sRGB.cube 所在 colormanagement 目录")
    args = ap.parse_args()

    cm = args.ocio
    if not cm:
        sys.exit("gen_look_luts: OCIO directory not auto-detected; pass --ocio /path/to/colormanagement or set BLENDER_OCIO_DIR")
    if os.path.isfile(cm):
        cm = os.path.dirname(cm)
    cfg = os.path.join(cm, "config.ocio")
    if not os.path.isfile(cfg):
        sys.exit(f"gen_look_luts: config.ocio not found under {cm}")

    src = os.path.dirname(cfg) if os.path.basename(cfg) != "config.ocio" else os.path.dirname(cfg)
    out = os.path.abspath(args.out_dir)
    os.makedirs(out, exist_ok=True)

    # 1) AgX formation LUT：逐字节拷贝（数值不重算）
    cube_src = os.path.join(src, AGX_CUBE[1])
    if not os.path.isfile(cube_src):
        sys.exit(f"gen_look_luts: {cube_src} missing")
    shutil.copyfile(cube_src, os.path.join(out, "look_agx_srgb.cube"))

    # 2) 对比度曲线：逐字节拷贝（spi1d 文本，运行时解析 From/To/Length/样本）
    for name, rel in (LOOK_LUT_HI, LOOK_LUT_LO):
        p = os.path.join(src, rel)
        if not os.path.isfile(p):
            sys.exit(f"gen_look_luts: {p} missing")
        shutil.copyfile(p, os.path.join(out, "look_" + name))

    look = {
        "_comment": [
            "由 tools/gen_look_luts.py 从 Blender 自带 OCIO config 生成，勿手改。",
            "view_transform = AgX；look = AgX - Medium High Contrast；exposure -2.0 EV（烘进 blend）；",
            "encode_gain = 成片编码端 --gain 1:0.91:1。",
            "运行时链见 tools/gen_look_luts.py 文件头注释与 src/shared/look.hpp。",
        ],
        "view_transform": "AgX",
        "look": LOOK,
        "exposure_ev": -2.0,
        "encode_gain": [1.0, 0.91, 1.0],
        "ocio_config": cfg,
        "shaper": {"min": SHAPER[0], "max": SHAPER[1]},
        "agx_cube": {"file": "look_agx_srgb.cube", "domain_min": [0.0, 0.0, 0.0],
                     "domain_max": [1.0, 1.0, 1.0],
                     "note": "AgX Base sRGB formation LUT；输入为 E-gamut log2 归一化到 [0,1]"},
        "contrast_curve": {"file": "look_" + LOOK_LUT_HI[0]},
        "contrast_base": {"file": "look_" + LOOK_LUT_LO[0]},
        # look 模型（见 src/shared/look.hpp）：y = look_mix * lu(e(y)) + (1-look_mix) * y。
        # 0.2 来自离线帧拟合（tools/check_look.py）：离线 look 在显示参考值上只有中等强度。
        "look_mix": 0.2,
        # scene-linear 进入 AgX 链前是否需分通道增益：由 tools/check_look.py 的标定决定（默认 1）。
        "scene_scale": SCENE_SCALE,
        # OCIO config.ocio 中 AgX display 的两个矩阵（scene-linear Rec.709 <-> AgX 的 E-gamut 容器）：
        #   "Linear Rec.709 -> Linear FilmLight E-Gamut"（display 的 from_reference 第一步）
        #   逆矩阵用于 look 在 view 之前（AgX Log）执行时的回程。
        "matrix_rec709_to_egamut": REC709_TO_EGAMUT,
        "matrix_egamut_to_rec709": EGAMUT_TO_REC709,
    }
    with open(os.path.join(out, "look.json"), "w", encoding="utf-8") as f:
        json.dump(look, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"[gen_look_luts] wrote {out}/look.json + look_agx_srgb.cube + 2 spi1d curves")


if __name__ == "__main__":
    main()
