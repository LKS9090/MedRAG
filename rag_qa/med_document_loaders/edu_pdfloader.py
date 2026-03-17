import cv2
import fitz
import numpy as np
from PIL import Image
from tqdm import tqdm
from typing import Iterator
from edu_ocr import get_ocr
from langchain_core.documents import Document
from langchain_core.document_loaders import BaseLoader

PDF_OCR_THRESHOLD = (0.6, 0.6)

class OCRPDFLoader(BaseLoader):
    """医疗 PDF 文档加载器（支持指南/说明书/病历）"""

    def __init__(self, file_path: str) -> None:
        self.file_path = file_path

    def lazy_load(self) -> Iterator[Document]:
        line = self.pdf2text()
        yield Document(page_content=line, metadata={"source": self.file_path})

    def pdf2text(self):
        ocr = get_ocr()
        doc = fitz.open(self.file_path)
        resp = ""
        
        b_unit = tqdm(total=doc.page_count, desc="医疗 PDF 处理进度")
        
        for i, page in enumerate(doc):
            b_unit.set_description(f"处理第 {i+1}/{doc.page_count} 页")
            b_unit.refresh()
            
            # 提取文本
            text = page.get_text("text")
            resp += text + "\n"
            
            # 医疗图片特殊处理（检查单/X 光片等）
            img_list = page.get_image_info(xrefs=True)
            for img in img_list:
                if xref := img.get("xref"):
                    bbox = img["bbox"]
                    
                    # 阈值过滤（避免小图标干扰）
                    if ((bbox[2] - bbox[0]) / (page.rect.width) < PDF_OCR_THRESHOLD[0]
                            or (bbox[3] - bbox[1]) / (page.rect.height) < PDF_OCR_THRESHOLD[1]):
                        continue
                    
                    pix = fitz.Pixmap(doc, xref)
                    
                    # 医疗影像旋转校正
                    if int(page.rotation) != 0:
                        img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, -1)
                        tmp_img = Image.fromarray(img_array)
                        ori_img = cv2.cvtColor(np.array(tmp_img), cv2.COLOR_RGB2BGR)
                        rot_img = self.rotate_img(img=ori_img, angle=360 - page.rotation)
                        img_array = cv2.cvtColor(rot_img, cv2.COLOR_RGB2BGR)
                    else:
                        img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, -1)
                    
                    # OCR 识别（医疗术语优化）
                    result, _ = ocr(img_array)
                    if result:
                        ocr_result = [line[1] for line in result]
                        resp += "\n".join(ocr_result)
                        logger.info(f"识别到医疗图片内容：{len(ocr_result)} 行")
            
            b_unit.update(1)
        
        return resp

    def rotate_img(self, img, angle):
        h, w = img.shape[:2]
        rotate_center = (w / 2, h / 2)
        M = cv2.getRotationMatrix2D(rotate_center, angle, 1.0)
        new_w = int(h * np.abs(M[0, 1]) + w * np.abs(M[0, 0]))
        new_h = int(h * np.abs(M[0, 0]) + w * np.abs(M[0, 1]))
        M[0, 2] += (new_w - w) / 2
        M[1, 2] += (new_h - h) / 2
        rotated_img = cv2.warpAffine(img, M, (new_w, new_h))
        return rotated_img


if __name__ == '__main__':
    # 测试医疗 PDF 加载
    pdf_loader = OCRPDFLoader(file_path=r"samples/高血压防治指南.pdf")
    doc = pdf_loader.load()
    
    print(f"文档来源：{doc[0].metadata['source']}")
    print(f"文本长度：{len(doc[0].page_content)}")
    print(f"前 500 字符预览:\n{doc[0].page_content[:500]}")
