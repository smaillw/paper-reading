import fitz
import os

pdf_path = r"C:\Users\Administrator\Documents\xwechat_files\wxid_ppb87dh1s0ri22_f516\msg\file\2026-09\论文\论文\U-Net Convolutional Networks for Biomedical.pdf"
out_dir = r"D:\论文学习\unet_website\images"

doc = fitz.open(pdf_path)

# Render specific page regions as high-res PNGs
# Page coordinates: (x0, y0, x1, y1) in points
# We'll render the figure areas based on visual inspection

figures = {
    # Fig.1: U-Net architecture - page 2 (index 1), upper half
    "fig1_unet_architecture": {
        "page": 1,
        "clip": (72, 100, 540, 420),  # approximate area
        "zoom": 3.0
    },
    # Fig.2: Overlap-tile strategy - page 3 (index 2), upper half
    "fig2_overlap_tile": {
        "page": 2,
        "clip": (120, 100, 490, 340),
        "zoom": 3.0
    },
    # Fig.3: HeLa cells - page 5 (index 4), upper portion
    "fig3_hela_cells": {
        "page": 4,
        "clip": (72, 100, 540, 280),
        "zoom": 3.0
    },
    # Fig.4: ISBI cell tracking - page 7 (index 6), upper portion
    "fig4_isbi_results": {
        "page": 6,
        "clip": (72, 100, 540, 280),
        "zoom": 3.0
    },
}

for name, info in figures.items():
    page = doc[info["page"]]
    mat = fitz.Matrix(info["zoom"], info["zoom"])
    clip_rect = fitz.Rect(*info["clip"])
    pix = page.get_pixmap(matrix=mat, clip=clip_rect)
    out_path = os.path.join(out_dir, f"{name}.png")
    pix.save(out_path)
    print(f"Saved: {out_path} ({pix.width}x{pix.height})")

doc.close()
print("Done rendering figures.")
