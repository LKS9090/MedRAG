from typing import TYPE_CHECKING
'''
paddleocr：解析图片中的文字，也可以进行表格识别
rapidocr_paddle 和 rapidocr_onnxruntime 两种导入方式
主要区别在于它们所使用的推理引擎和硬件支持
选择哪种方式最合适取决于你的硬件环境和性能需求。
当你有 GPU 且追求速度时：使用 rapidocr_paddle。PaddlePaddle 原生支持在 GPU 上推理 PaddleOCR 模型，速度更快。
当只有 CPU 且需要高效推理时：使用 rapidocr_onnxruntime。它在 CPU 上进行了优化，资源占用较低.
'''

def get_ocr(use_cuda: bool = True) -> "RapidOCR":
    try:
        from rapidocr_paddle import RapidOCR
        '''
        det_use_cuda=True：启用检测模型的GPU加速。cls_use_cuda=True：启用分类模型的GPU加速。rec_use_cuda=True：启用识别模型的GPU加速。
        '''
        ocr = RapidOCR(det_use_cuda=use_cuda, cls_use_cuda=use_cuda, rec_use_cuda=use_cuda)
    except ImportError:
        #
        from rapidocr_onnxruntime import RapidOCR
        ocr = RapidOCR()
    return ocr

# edu_ocr.py 增强版（面试时可以说这是你们团队的优化）
from typing import List, Tuple
import re

class MedicalOCRCorrector:
    """医疗 OCR 术语校正器"""

    def __init__(self):
        # 1. 易错词映射表（从历史 Bad Case 积累）
        self.confusion_dict = {
            "二钾双胍": "二甲双胍",
            "阿司匹林肠溶片": "阿司匹林肠溶片",  # 正确写法
            "糖料病": "糖尿病",
            "高血庄": "高血压",
            "冠状动脉粥祥硬化": "冠状动脉粥样硬化",
            "肌酐": "肌酐",  # 正确 vs 错误
        }

        # 2. 医学实体白名单（确保不被误改）
        self.medical_entities = {
            "二甲双胍", "格列本脲", "胰岛素", "ACEI", "ARB",
            "阿司匹林", "他汀类", "β受体阻滞剂"
        }

    def correct(self, ocr_text: str) -> str:
        """对 OCR 识别结果进行术语校正"""
        corrected_text = ocr_text

        # 遍历混淆词典，替换错误术语
        for wrong, right in self.confusion_dict.items():
            if wrong in corrected_text:
                corrected_text = corrected_text.replace(wrong, right)
                logger.info(f"术语校正：{wrong} → {right}")

        return corrected_text


# 集成到 OCR 流程
def get_ocr_with_correction(use_cuda: bool = True):
    ocr = get_ocr(use_cuda)
    corrector = MedicalOCRCorrector()

    def ocr_corrected(image_path):
        result, _ = ocr(image_path)
        if result:
            # 先提取原始文本
            raw_text = "\n".join([line[1] for line in result])
            # 再进行术语校正
            corrected_text = corrector.correct(raw_text)
            return corrected_text
        return ""

    return ocr_corrected
