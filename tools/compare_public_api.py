#!/usr/bin/env python3
"""Compare the delivered SDK with the unmodified public MediaPipe Python API."""

import argparse
import ctypes
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import struct

from prepare_reference import MODEL_SHA256
from public_reference import LIBRARY_SHA256, release_identity


LENGTHS = [1, 2, 3, 4, 8, 16, 24, 32, 64, 96, 124, 125, 126, 127, 128, 129, 256, 512, 1024, 10240]
PHRASES = {
    "zh": [
        "今天的天气很适合出门散步。", "我们正在测试不同长度的语言识别文本。",
        "这副智能眼镜可以记录旅途中的声音和画面。", "请在会议结束以后发送完整的记录。",
        "桌上的茶已经凉了，窗外还有几只小鸟。", "每个输入都会交给两个独立的接口处理。",
    ],
    "en": [
        "We are testing language identification with different text lengths.",
        "The weather is pleasant and the park is quiet this morning.",
        "These smart glasses capture sound and video during the journey.",
        "Please send the complete meeting notes when everyone has finished.",
        "There is a cup of tea beside the book on the wooden table.",
        "Each input is processed independently by both public interfaces.",
    ],
    "ja": [
        "今日は公園をゆっくり散歩しました。", "長さの異なる文章で言語の識別を確認しています。",
        "この眼鏡は旅行中の音声と映像を記録できます。", "会議が終わったら記録を送ってください。",
        "机の上には本と温かいお茶が置いてあります。", "同じ文章を二つのインターフェースで処理します。",
    ],
    "ko": [
        "오늘은 날씨가 좋아서 공원을 산책했습니다.",
        "길이가 서로 다른 문장으로 언어 감지를 확인하고 있습니다.",
        "이 안경은 여행 중에 소리와 영상을 기록할 수 있습니다.",
        "회의가 끝나면 전체 기록을 보내 주세요.",
        "책상 위에는 책 한 권과 따뜻한 차가 있습니다.",
        "같은 입력을 두 개의 인터페이스에서 처리합니다.",
    ],
    "es": [
        "Estamos comprobando la identificación del idioma con textos de distintas longitudes.",
        "Hace buen tiempo y el parque está tranquilo esta mañana.",
        "Estas gafas inteligentes graban sonido y vídeo durante el viaje.",
        "Por favor envía las notas completas cuando termine la reunión.",
        "Hay una taza de té junto al libro sobre la mesa de madera.",
        "La misma entrada se procesa de forma independiente en ambas interfaces.",
    ],
    "ar": [
        "نحن نختبر التعرف على اللغة باستخدام نصوص ذات أطوال مختلفة.",
        "الطقس جميل والحديقة هادئة في هذا الصباح.",
        "تسجل هذه النظارات الذكية الصوت والصورة أثناء الرحلة.",
        "يرجى إرسال الملاحظات كاملة بعد انتهاء الاجتماع.",
        "يوجد كوب من الشاي بجوار الكتاب على الطاولة الخشبية.",
        "تتم معالجة النص نفسه بشكل مستقل باستخدام واجهتين.",
    ],
    "fr": [
        "Nous vérifions la détection de langue avec des textes de différentes longueurs.",
        "Il fait beau et le parc est calme ce matin.",
        "Ces lunettes intelligentes enregistrent le son et les images pendant le voyage.",
        "Veuillez envoyer les notes complètes après la réunion.",
        "Une tasse de thé est posée près du livre sur la table en bois.",
        "La même entrée est traitée indépendamment par les deux interfaces.",
    ],
    "de": [
        "Wir prüfen die Spracherkennung mit Texten unterschiedlicher Länge.",
        "Das Wetter ist angenehm und der Park ist heute Morgen ruhig.",
        "Diese intelligente Brille zeichnet während der Reise Ton und Video auf.",
        "Bitte sende nach der Besprechung die vollständigen Notizen.",
        "Neben dem Buch steht eine Tasse Tee auf dem Holztisch.",
        "Derselbe Text wird von beiden Schnittstellen unabhängig verarbeitet.",
    ],
}


def bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def prediction(language, confidence):
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise ValueError("invalid probability returned by an API")
    return {"language": language, "confidence": confidence,
            "float32_hex": f"0x{bits(confidence):08x}"}


def generate_samples(seed):
    rng = random.Random(seed)
    for length in LENGTHS:
        for language, phrases in PHRASES.items():
            pieces, total = [], 0
            separator = "" if language in {"zh", "ja"} else " "
            while total < length:
                piece = rng.choice(phrases) + separator
                pieces.append(piece)
                total += len(piece)
            text = "".join(pieces)[:length]
            yield {"id": f"{language}_{length:05d}", "source_language": language,
                   "characters": len(text), "utf8_bytes": len(text.encode("utf-8")),
                   "text": text}


class CResult(ctypes.Structure):
    _fields_ = [("language", ctypes.c_char_p), ("confidence", ctypes.c_float),
                ("is_reliable", ctypes.c_bool)]


class Sdk:
    def __init__(self, path):
        self.library = ctypes.CDLL(str(path.resolve()))
        self.library.langid_create.argtypes = [ctypes.c_float]
        self.library.langid_create.restype = ctypes.c_void_p
        self.library.langid_detect.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
        self.library.langid_detect.restype = CResult
        self.library.langid_destroy.argtypes = [ctypes.c_void_p]
        self.library.langid_destroy.restype = None
        self.handle = self.library.langid_create(0.5)
        if not self.handle:
            raise RuntimeError("SDK handle allocation failed")

    def detect(self, text):
        raw = text.encode("utf-8")
        result = self.library.langid_detect(self.handle, raw, len(raw))
        output = prediction(result.language.decode("utf-8"), result.confidence)
        output["is_reliable"] = bool(result.is_reliable)
        return output

    def close(self):
        self.library.langid_destroy(self.handle)
        self.handle = None


def public_result(detector, text):
    return [prediction(item.language_code, item.probability)
            for item in detector.detect(text).languages]


def render_report(report):
    summary = report["summary"]
    lines = ["# 随机文本与官方公开接口对比", "",
             f"北京时间：{report['tested_at_beijing']}。平台：{report['platform']['system']} {report['platform']['machine']}。", "",
             "## 结论", "",
             f"共 {summary['total']} 条随机样本，覆盖 {len(LENGTHS)} 种长度、8 种语言。"
             f"标签一致 {summary['label_matches']}/{summary['total']}；"
             f"置信度 float32 位模式一致 {summary['confidence_bit_matches']}/{summary['total']}；"
             f"两者同时一致 {summary['strict_matches']}/{summary['total']}。", "",
             "判定只比较标签和原始 float32 位模式，不使用误差容差。ULP 距离仅用于描述差异，不作为通过条件。", "",
             "## 对比配置", "",
             "- SDK：已交付动态库的 `langid_create`／`langid_detect` 接口。",
             "- 官方：MediaPipe 1.2.3 的公开 `LanguageDetector.detect()`，CPU、Top-1。",
             "- 两者使用同一份 SHA-256 固定模型；每条输入分别调用两次，检查结果重复性。",
             "- 官方输出过滤阈值使用最小正正常 float32（位模式 `0x00800000`），仅控制分类结果过滤。该值远低于 111 类归一化输出的 Top-1 下界，不影响所比较的 Top-1 概率。",
             "- 实测公开接口传入阈值 0 时，部分短文本返回空结果；探测结果原样保存在 JSON 中。未修改官方包或 SDK。",
             ("- 官方运行日志显示创建了 CPU XNNPACK 委托。"
              if report["official"].get("xnnpack_creation_logged") else
              "- 官方执行配置记录在配套 JSON 报告中。"), "",
             "## 按长度汇总", "",
             "字符数按 Unicode 码点统计，完整文本及 UTF-8 字节数见 JSON。", "",
             "| 字符数 | 样本数 | 标签一致 | 置信度逐位一致 | 同时一致 |",
             "| ---: | ---: | ---: | ---: | ---: |"]
    for row in report["by_length"]:
        lines.append(f"| {row['characters']} | {row['total']} | {row['label_matches']} | {row['confidence_bit_matches']} | {row['strict_matches']} |")
    lines += ["", "## 逐条结果", "",
              "概率显示 9 位有效数字；原始位模式是严格判定依据。完整随机文本保存在 JSON，表中仅显示前 28 个字符。", "",
              "| 样本 | 文本预览 | SDK 标签 | 官方标签 | SDK 置信度 | 官方置信度 | SDK 位模式 | 官方位模式 | 结果 |",
              "| --- | --- | --- | --- | ---: | ---: | --- | --- | --- |"]
    for sample in report["samples"]:
        sdk = sample["sdk"]
        official = sample["official"][0] if sample["official"] else None
        preview = sample["text"][:28].replace("|", "\\|").replace("\n", " ")
        if len(sample["text"]) > 28:
            preview += "…"
        label = official["language"] if official else "空结果"
        confidence = f"{official['confidence']:.9g}" if official else "无"
        word = official["float32_hex"] if official else "无"
        status = "通过" if sample["strict_match"] else "不一致"
        lines.append(f"| {sample['id']} | {preview} | {sdk['language']} | {label} | {sdk['confidence']:.9g} | {confidence} | `{sdk['float32_hex']}` | `{word}` | {status} |")
    lines += ["", "## 验收边界", "",
              "本次直接调用发布版公开接口，按固定平台、发布库摘要与原始 float32 位模式严格比对；其他平台与 CPU 需独立验证。",
              "配套 JSON 报告包含完整输入、配置、包版本、原生库摘要、逐条位模式和过滤探测结果。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk-library", type=Path, default=Path("dist/macos-arm64/lib/liblangid.0.1.0.dylib"))
    parser.add_argument("--model", type=Path, default=Path("models/language_detector.tflite"))
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--json-output", type=Path, default=Path("tests/public_api_comparison.json"))
    parser.add_argument("--report-output", type=Path, default=Path("docs/public-api-comparison.md"))
    parser.add_argument("--runtime-log", type=Path, help="Capture stderr externally and attach the observed runtime log")
    args = parser.parse_args()
    if hashlib.sha256(args.model.read_bytes()).hexdigest() != MODEL_SHA256:
        raise ValueError("model differs from the frozen official artifact")
    import mediapipe as mp
    official_path, cpu, system_build = release_identity(mp)
    from datetime import datetime
    from zoneinfo import ZoneInfo
    threshold = float.fromhex("0x1p-126")
    base = mp.tasks.BaseOptions(model_asset_path=str(args.model.resolve()),
                                delegate=mp.tasks.BaseOptions.Delegate.CPU)

    def create(score):
        options = mp.tasks.text.LanguageDetectorOptions(
            base_options=base, max_results=1, score_threshold=score)
        return mp.tasks.text.LanguageDetector.create_from_options(options)

    probes = []
    for score in (0.0, threshold):
        with create(score) as detector:
            for text in ("a", "i", "好", "hello", "😀"):
                probes.append({"text": text, "score_threshold": score,
                               "score_threshold_float32_hex": f"0x{bits(score):08x}",
                               "official": public_result(detector, text)})
    samples = []
    sdk = Sdk(args.sdk_library)
    try:
        with create(threshold) as official:
            for sample in generate_samples(args.seed):
                actual = sdk.detect(sample["text"])
                expected = public_result(official, sample["text"])
                sdk_repeat = sdk.detect(sample["text"])
                official_repeat = public_result(official, sample["text"])
                if len(expected) > 1:
                    raise ValueError("official interface ignored max_results=1")
                top = expected[0] if expected else None
                labels_equal = top is not None and actual["language"] == top["language"]
                confidence_equal = top is not None and actual["float32_hex"] == top["float32_hex"]
                samples.append({**sample, "sdk": actual, "official": expected,
                                "sdk_repeat_identical": actual == sdk_repeat,
                                "official_repeat_identical": expected == official_repeat,
                                "label_match": labels_equal, "confidence_bits_match": confidence_equal,
                                "strict_match": labels_equal and confidence_equal,
                                "ulp_distance": abs(bits(actual["confidence"]) - bits(top["confidence"])) if top else None})
    finally:
        sdk.close()
    total = len(samples)
    summary = {"total": total, "official_empty": sum(not x["official"] for x in samples),
               "label_matches": sum(x["label_match"] for x in samples),
               "confidence_bit_matches": sum(x["confidence_bits_match"] for x in samples),
               "strict_matches": sum(x["strict_match"] for x in samples),
               "all_runs_repeatable": all(x["sdk_repeat_identical"] and x["official_repeat_identical"] for x in samples),
               "max_ulp_distance": max((x["ulp_distance"] for x in samples if x["ulp_distance"] is not None), default=None)}
    by_length = []
    for length in LENGTHS:
        group = [x for x in samples if x["characters"] == length]
        by_length.append({"characters": length, "total": len(group),
                          "label_matches": sum(x["label_match"] for x in group),
                          "confidence_bit_matches": sum(x["confidence_bits_match"] for x in group),
                          "strict_matches": sum(x["strict_match"] for x in group)})
    native_libraries = [{"path": str(official_path), "sha256": LIBRARY_SHA256}]
    report = {
        "format_version": 1, "tested_at_beijing": datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M"),
        "seed": args.seed, "platform": {"system": platform.system(), "machine": platform.machine(), "release": platform.release(),
                                        "cpu": cpu, "system_build": system_build},
        "python_version": platform.python_version(),
        "comparison": "language equality AND exact float32 bit-pattern equality; no tolerance",
        "official": {"package": "mediapipe", "version": mp.__version__,
                     "api": "mediapipe.tasks.text.LanguageDetector.detect",
                     "delegate": "CPU", "max_results": 1, "score_threshold": threshold,
                     "score_threshold_float32_hex": f"0x{bits(threshold):08x}",
                     "native_libraries": native_libraries},
        "sdk": {"api": "langid_detect", "threshold": 0.5,
                "library": str(args.sdk_library.resolve()), "sha256": hashlib.sha256(args.sdk_library.read_bytes()).hexdigest()},
        "model_sha256": MODEL_SHA256, "filter_probes": probes,
        "summary": summary, "by_length": by_length, "samples": samples,
    }
    if args.runtime_log:
        runtime_log = args.runtime_log.read_text(encoding="utf-8", errors="replace")
        report["official"]["runtime_stderr"] = runtime_log
        report["official"]["xnnpack_creation_logged"] = "Created TensorFlow Lite XNNPACK delegate for CPU" in runtime_log
    for path in (args.json_output, args.report_output):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.json_output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.report_output.write_text(render_report(report), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(f"JSON: {args.json_output}; report: {args.report_output}")
    return 0 if summary["strict_matches"] == total and summary["all_runs_repeatable"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
