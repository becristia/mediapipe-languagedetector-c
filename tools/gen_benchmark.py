#!/usr/bin/env python3
"""Generate bit-exact fixtures from the independently built official runner."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from validate_benchmark import validate_corpus


TEXTS = [
    "", "Hello world!", "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG.",
    "This is a language identification test with enough English words.",
    "你好，世界！", "这是一段用于测试语言识别的中文文本。", "中华人民共和国",
    "こんにちは世界", "これは日本語の文章です。よろしくお願いします。",
    "안녕하세요 세계", "이 문장은 언어 감지를 시험하기 위한 한국어입니다.",
    "Hola mundo, ¿cómo estás?", "Esta es una frase escrita en español.",
    "مرحبا بالعالم", "هذه جملة عربية لاختبار التعرف على اللغة.",
    "Bonjour tout le monde, comment allez-vous ?", "Le français est une langue romane.",
    "Guten Tag, wie geht es Ihnen?", "Dies ist ein deutscher Satz zur Spracherkennung.",
    "Olá mundo, como você está?", "Questa è una frase in italiano.",
    "Привет мир! Это предложение на русском языке.",
    "Це речення українською мовою для перевірки.",
    "नमस्ते दुनिया, यह हिंदी भाषा में एक वाक्य है।",
    "বাংলা ভাষায় লেখা একটি পরীক্ষামূলক বাক্য।",
    "สวัสดีชาวโลก นี่คือประโยคภาษาไทย", "Xin chào thế giới, đây là một câu tiếng Việt.",
    "Merhaba dünya, bu Türkçe bir cümledir.", "Hallo wereld, dit is een Nederlandse zin.",
    "Det här är en svensk mening för språkidentifiering.",
    "To jest zdanie napisane w języku polskim.", "Toto je věta napsaná v českém jazyce.",
    "Αυτή είναι μια πρόταση στην ελληνική γλώσσα.", "זה משפט בעברית לזיהוי שפה.",
    "این یک جمله فارسی برای تشخیص زبان است.", "Halo dunia, ini adalah kalimat bahasa Indonesia.",
    "Ini ialah ayat dalam bahasa Melayu.", "Ito ay isang pangungusap sa wikang Filipino.",
    "Hii ni sentensi ya Kiswahili ya kupima utambuzi wa lugha.",
    "0123456789", "123 456 789", "!@#$%^&*()[]{}", "😀😂🌍🚀", "   ", "\t\r\n",
    "a", "I", "hi", "HI", "OK", "你好", "ありがとう", "مرحبا",
    "Hello 世界，这是 mixed language text.", "English العربية 中文 日本語 한국어",
    "Cafe café CAFÉ Straße STRASSE", "é e\u0301 Å å Ö ö", "a\0b", "\0",
    "a" * 125, "a" * 126, "a" * 127, "中" * 127,
    "Hello world. " * 800,
    "The first part of this input is deliberately repeated. " * 6 + "最后一段中文",
    "İ", "AİB", "Å", "Ω", "K" + "a" * 200,
]


def run_case(runner, model, raw, timeout):
    completed = subprocess.run(
        [str(runner), str(model), raw.hex()], check=True,
        capture_output=True, text=True, timeout=timeout,
    )
    result = json.loads(completed.stdout)
    if not result.get("checkpoints"):
        raise ValueError("official runner did not produce checkpoints")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--timeout", type=float, default=10.0)
    args = parser.parse_args()
    runner, model = args.runner.resolve(), args.model.resolve()
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    if digest != "7db4f23dfe1ad8966b050b419a865da451143fd43eb6b606a256aadeeb1e5417":
        raise ValueError("model SHA-256 does not match the frozen contract")
    samples = []
    for index, text in enumerate(TEXTS):
        raw = text.encode("utf-8")
        first = run_case(runner, model, raw, args.timeout)
        second = run_case(runner, model, raw, args.timeout)
        if first != second:
            raise ValueError(f"official output is not repeatable for case {index}")
        samples.append({"id": f"case_{index:03d}", "input_hex": raw.hex(), **first})
    output = {
        "format_version": 1,
        "model_sha256": digest,
        "provenance": json.loads(args.manifest.read_text(encoding="utf-8")),
        "samples": samples,
    }
    validate_corpus(output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Recorded {len(samples)} twice-verified official samples: {args.output}")


if __name__ == "__main__":
    main()
