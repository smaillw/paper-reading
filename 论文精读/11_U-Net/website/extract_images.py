import fitz
import os

pdf_path = r"C:\Users\Administrator\Documents\xwechat_files\wxid_ppb87dh1s0ri22_f516\msg\file\2026-09\论文\论文\U-Net Convolutional Networks for Biomedical.pdf"
out_dir = r"D:\论文学习\unet_website\images"
os.makedirs(out_dir, exist_ok=True)

doc = fitz.open(pdf_path)
print(f"Total pages: {len(doc)}")

# First, list all embedded images per page
for page_num in range(len(doc)):
    page = doc[page_num]
    images = page.get_images(full=True)
    print(f"Page {page_num+1}: {len(images)} embedded images")
    for i, img in enumerate(images):
        xref = img[0]
        base_image = doc.extract_image(xref)
        image_bytes = base_image["image"]
        image_ext = base_image["ext"]
        out_path = os.path.join(out_dir, f"p{page_num+1}_img{i+1}.{image_ext}")
        with open(out_path, "wb") as f:
            f.write(image_bytes)
        print(f"  Saved: {out_path} ({len(image_bytes)} bytes, {image_ext})")

doc.close()
print("Done extracting embedded images.")
