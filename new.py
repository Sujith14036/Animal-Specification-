import asyncio
import os
import sys
import tkinter as tk
from tkinter import ttk, messagebox
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

from deep_translator import GoogleTranslator
from googletrans import Translator as GoogleTransTranslator
import langid
from langdetect import DetectorFactory, LangDetectException, detect_langs
from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate


# Make langdetect deterministic
DetectorFactory.seed = 0


def configure_tk_environment() -> None:
    """Set Tcl/Tk library paths when Python fails to discover them on Windows."""
    if os.environ.get("TCL_LIBRARY") and os.environ.get("TK_LIBRARY"):
        return

    roots = {
        Path(sys.base_prefix),
        Path(sys.exec_prefix),
        Path(sys.executable).resolve().parent.parent,
    }

    tcl_candidates = []
    tk_candidates = []
    for root in roots:
        tcl_candidates.extend(
            [
                root / "tcl" / "tcl8.6",
                root / "tcl" / "tcl8.7",
                root / "lib" / "tcl8.6",
                root / "lib" / "tcl8.7",
            ]
        )
        tk_candidates.extend(
            [
                root / "tcl" / "tk8.6",
                root / "tcl" / "tk8.7",
                root / "lib" / "tk8.6",
                root / "lib" / "tk8.7",
            ]
        )

    for path in tcl_candidates:
        if (path / "init.tcl").exists():
            os.environ.setdefault("TCL_LIBRARY", str(path))
            break

    for path in tk_candidates:
        if (path / "tk.tcl").exists():
            os.environ.setdefault("TK_LIBRARY", str(path))
            break


@dataclass
class DetectionResult:
    language_code: str
    language_name: str
    confidence: float
    method: str
    transformed_text: Optional[str] = None


class LanguageDetector:
    """
    Multistage detector:
      1) Direct language detection using langdetect
      2) For ASCII/romanized text, transliteration-based rescue detection
    """

    LANGUAGE_NAMES: Dict[str, str] = {
        "af": "Afrikaans",
        "ar": "Arabic",
        "bg": "Bulgarian",
        "bn": "Bengali",
        "ca": "Catalan",
        "cs": "Czech",
        "cy": "Welsh",
        "da": "Danish",
        "de": "German",
        "el": "Greek",
        "en": "English",
        "es": "Spanish",
        "et": "Estonian",
        "fa": "Persian",
        "fi": "Finnish",
        "fr": "French",
        "gu": "Gujarati",
        "he": "Hebrew",
        "hi": "Hindi",
        "hr": "Croatian",
        "hu": "Hungarian",
        "id": "Indonesian",
        "it": "Italian",
        "ja": "Japanese",
        "kn": "Kannada",
        "ko": "Korean",
        "lt": "Lithuanian",
        "lv": "Latvian",
        "mk": "Macedonian",
        "ml": "Malayalam",
        "mr": "Marathi",
        "ne": "Nepali",
        "nl": "Dutch",
        "no": "Norwegian",
        "pa": "Punjabi",
        "or": "Odia",
        "pl": "Polish",
        "pt": "Portuguese",
        "ro": "Romanian",
        "ru": "Russian",
        "sk": "Slovak",
        "sl": "Slovenian",
        "so": "Somali",
        "sq": "Albanian",
        "sv": "Swedish",
        "sw": "Swahili",
        "ta": "Tamil",
        "te": "Telugu",
        "th": "Thai",
        "tl": "Tagalog",
        "tr": "Turkish",
        "uk": "Ukrainian",
        "ur": "Urdu",
        "vi": "Vietnamese",
        "zh-cn": "Chinese (Simplified)",
        "zh-tw": "Chinese (Traditional)",
    }

    ROMAN_TARGETS: Dict[str, str] = {
        "ta": sanscript.TAMIL,
        "hi": sanscript.DEVANAGARI,
        "te": sanscript.TELUGU,
        "kn": sanscript.KANNADA,
        "ml": sanscript.MALAYALAM,
        "bn": sanscript.BENGALI,
        "gu": sanscript.GUJARATI,
        "mr": sanscript.DEVANAGARI,
        "pa": sanscript.GURMUKHI,
        "or": sanscript.ORIYA,
    }

    # Multiple roman input conventions supported by indic-transliteration
    ROMAN_SOURCES: Tuple[str, ...] = (
        sanscript.ITRANS,
        sanscript.HK,
        sanscript.VELTHUIS,
        sanscript.IAST,
    )

    def _language_name(self, code: str) -> str:
        return self.LANGUAGE_NAMES.get(code, code)

    @staticmethod
    def _is_ascii_text(text: str) -> bool:
        return all(ord(ch) < 128 for ch in text)

    def _should_try_transliteration(self, text: str) -> bool:
        if not self._is_ascii_text(text):
            return False

        tokens = text.split()
        if len(tokens) != 1:
            return False

        token = tokens[0].strip()
        if len(token) < 3 or len(token) > 24:
            return False

        # Restrict transliteration rescue to simple romanized word-like inputs.
        if not token.replace("-", "").replace("'", "").isalpha():
            return False

        return True

    def _direct_detect(self, text: str) -> Optional[DetectionResult]:
        try:
            predictions = detect_langs(text)
            if not predictions:
                return None

            top = predictions[0]
            code = top.lang
            return DetectionResult(
                language_code=code,
                language_name=self._language_name(code),
                confidence=float(top.prob),
                method="Direct detection",
            )
        except LangDetectException:
            return None

    def _langid_detect(self, text: str) -> Optional[DetectionResult]:
        try:
            code, score = langid.classify(text)
            return DetectionResult(
                language_code=code,
                language_name=self._language_name(code),
                confidence=0.70,
                method=f"Secondary detection (langid, score={score:.3f})",
            )
        except Exception:
            return None

    def _transliteration_detect(self, text: str) -> Optional[DetectionResult]:
        best: Optional[DetectionResult] = None

        for source_scheme in self.ROMAN_SOURCES:
            for lang_code, target_scheme in self.ROMAN_TARGETS.items():
                try:
                    transformed = transliterate(text, source_scheme, target_scheme)
                except Exception:
                    continue

                if not transformed or transformed.strip() == "":
                    continue

                try:
                    preds = detect_langs(transformed)
                except LangDetectException:
                    continue

                if not preds:
                    continue

                # Score the probability assigned to expected target language
                score = 0.0
                for item in preds:
                    if item.lang == lang_code:
                        score = float(item.prob)
                        break

                if score <= 0.0:
                    continue

                # Slight penalty because this is an inferred path
                adjusted_score = score * 0.92

                candidate = DetectionResult(
                    language_code=lang_code,
                    language_name=self._language_name(lang_code),
                    confidence=adjusted_score,
                    method=f"Romanized transliteration ({source_scheme} -> {target_scheme})",
                    transformed_text=transformed,
                )

                if best is None or candidate.confidence > (best.confidence + 0.03):
                    best = candidate

        return best

    def _transliterate_to_language(self, text: str, lang_code: str) -> Optional[str]:
        target_scheme = self.ROMAN_TARGETS.get(lang_code)
        if not target_scheme:
            return None

        for source_scheme in self.ROMAN_SOURCES:
            try:
                transformed = transliterate(text, source_scheme, target_scheme)
                if transformed and transformed.strip():
                    return transformed
            except Exception:
                continue

        return None

    def _google_detect_ascii(self, text: str) -> Optional[str]:
        async def _detect() -> Optional[str]:
            async with GoogleTransTranslator() as translator:
                result = await asyncio.wait_for(translator.detect(text), timeout=2.5)
                return getattr(result, "lang", None)

        try:
            return asyncio.run(_detect())
        except Exception:
            return None

    def detect(self, text: str) -> DetectionResult:
        cleaned = " ".join(text.strip().split())
        if not cleaned:
            raise ValueError("Please enter a sentence or word.")

        direct = self._direct_detect(cleaned)
        secondary = self._langid_detect(cleaned)

        translit = None
        if self._should_try_transliteration(cleaned):
            translit = self._transliteration_detect(cleaned)

        if direct and translit:
            # For short romanized words, direct langdetect can misclassify
            # (e.g., Tamil words as Finnish/Tagalog).
            suspicious_direct_codes = {"fi", "tl", "so", "et", "sw"}

            if direct.language_code in self.ROMAN_TARGETS and direct.confidence >= 0.80:
                return direct

            if direct.language_code in suspicious_direct_codes and translit.confidence >= 0.75:
                online_code = self._google_detect_ascii(cleaned)
                if online_code in self.ROMAN_TARGETS:
                    transformed = self._transliterate_to_language(cleaned, online_code)
                    return DetectionResult(
                        language_code=online_code,
                        language_name=self._language_name(online_code),
                        confidence=0.90,
                        method="Romanized disambiguation (online detect + transliteration)",
                        transformed_text=transformed,
                    )

            if (
                translit.language_code in self.ROMAN_TARGETS
                and translit.confidence >= 0.75
                and (
                    direct.language_code in suspicious_direct_codes
                    or direct.confidence < 0.99
                    or direct.language_code not in self.LANGUAGE_NAMES
                )
            ):
                return translit

            # Fallback preference rule
            if translit.confidence > max(0.60, direct.confidence + 0.10):
                return translit
            return direct

        # For ASCII multi-word inputs, langdetect can misclassify short informal English.
        # Use secondary model arbitration when models disagree.
        if direct and secondary and self._is_ascii_text(cleaned):
            token_count = len(cleaned.split())
            if (
                token_count >= 3
                and direct.language_code != secondary.language_code
                and direct.confidence < 0.95
            ):
                return DetectionResult(
                    language_code=secondary.language_code,
                    language_name=secondary.language_name,
                    confidence=max(direct.confidence, secondary.confidence),
                    method=f"Model arbitration ({direct.language_code} -> {secondary.language_code})",
                )

        if translit:
            return translit

        if direct:
            return direct

        return DetectionResult(
            language_code="unknown",
            language_name="Unknown",
            confidence=0.0,
            method="No confident prediction",
        )


class LanguageDetectorApp(tk.Tk):
    def __init__(self) -> None:
        configure_tk_environment()
        super().__init__()

        self.title("Multilingual Language Detector")
        self.geometry("860x700")
        self.minsize(760, 600)

        self.detector = LanguageDetector()
        self._build_ui()

    def _build_ui(self) -> None:
        container = ttk.Frame(self, padding=16)
        container.pack(fill="both", expand=True)

        title = ttk.Label(
            container,
            text="Language Detection System",
            font=("Segoe UI", 16, "bold"),
        )
        title.pack(anchor="w", pady=(0, 10))

        subtitle = ttk.Label(
            container,
            text="Enter text in any language (supports romanized Indic input like 'vannakam').",
            font=("Segoe UI", 10),
        )
        subtitle.pack(anchor="w", pady=(0, 12))

        self.input_text = tk.Text(container, height=8, wrap="word", font=("Segoe UI", 11))
        self.input_text.pack(fill="x")

        options_row = ttk.Frame(container)
        options_row.pack(fill="x", pady=(10, 4))
        ttk.Label(options_row, text="Translate to native language:").pack(side="left")

        self.target_lang_var = tk.StringVar(value="ta")
        self.target_choices = sorted(
            [(name, code) for code, name in self.detector.LANGUAGE_NAMES.items()],
            key=lambda item: item[0].lower(),
        )
        self.target_display_to_code = {name: code for name, code in self.target_choices}
        target_combo = ttk.Combobox(
            options_row,
            width=28,
            state="readonly",
            values=[name for name, _ in self.target_choices],
        )
        default_index = next(
            (i for i, (name, code) in enumerate(self.target_choices) if code == "ta"),
            0,
        )
        target_combo.current(default_index)
        target_combo.pack(side="left", padx=(8, 0))

        def _on_target_change(_: object) -> None:
            selected_name = target_combo.get()
            code = self.target_display_to_code.get(selected_name)
            if code:
                self.target_lang_var.set(code)

        target_combo.bind("<<ComboboxSelected>>", _on_target_change)

        button_row = ttk.Frame(container)
        button_row.pack(fill="x", pady=10)

        detect_btn = ttk.Button(button_row, text="Detect Language", command=self.on_detect)
        detect_btn.pack(side="left")

        clear_btn = ttk.Button(button_row, text="Clear", command=self.on_clear)
        clear_btn.pack(side="left", padx=(8, 0))

        result_frame = ttk.LabelFrame(container, text="Result", padding=12)
        result_frame.pack(fill="both", expand=True, pady=(8, 0))

        self.language_var = tk.StringVar(value="-")
        self.code_var = tk.StringVar(value="-")
        self.confidence_var = tk.StringVar(value="-")
        self.method_var = tk.StringVar(value="-")

        self._add_result_row(result_frame, "Language:", self.language_var)
        self._add_result_row(result_frame, "Code:", self.code_var)
        self._add_result_row(result_frame, "Confidence:", self.confidence_var)
        self._add_result_row(result_frame, "Method:", self.method_var)

        ttk.Label(result_frame, text="Transformed text (if transliteration used):").pack(
            anchor="w", pady=(10, 4)
        )
        self.transformed_box = tk.Text(result_frame, height=4, wrap="word", font=("Segoe UI", 10))
        self.transformed_box.pack(fill="both", expand=True)
        self.transformed_box.configure(state="disabled")

        ttk.Label(result_frame, text="Translation in selected native language:").pack(
            anchor="w", pady=(10, 4)
        )
        self.translation_box = tk.Text(result_frame, height=4, wrap="word", font=("Segoe UI", 10))
        self.translation_box.pack(fill="both", expand=True)
        self.translation_box.configure(state="disabled")

        ttk.Label(result_frame, text="Translation in detected language (native):").pack(
            anchor="w", pady=(10, 4)
        )
        self.detected_translation_box = tk.Text(
            result_frame, height=4, wrap="word", font=("Segoe UI", 10)
        )
        self.detected_translation_box.pack(fill="both", expand=True)
        self.detected_translation_box.configure(state="disabled")

    @staticmethod
    def _add_result_row(parent: ttk.Frame, label: str, variable: tk.StringVar) -> None:
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=2)

        ttk.Label(row, text=label, width=12).pack(side="left")
        ttk.Label(row, textvariable=variable, font=("Segoe UI", 10, "bold")).pack(side="left")

    def on_detect(self) -> None:
        text = self.input_text.get("1.0", "end").strip()
        if not text:
            messagebox.showwarning("Input required", "Please enter text first.")
            return

        try:
            result = self.detector.detect(text)
        except ValueError as exc:
            messagebox.showwarning("Input required", str(exc))
            return
        except Exception as exc:
            messagebox.showerror("Error", f"Detection failed: {exc}")
            return

        self.language_var.set(result.language_name)
        self.code_var.set(result.language_code)
        self.confidence_var.set(f"{result.confidence:.2%}")
        self.method_var.set(result.method)

        self.transformed_box.configure(state="normal")
        self.transformed_box.delete("1.0", "end")
        if result.transformed_text:
            self.transformed_box.insert("1.0", result.transformed_text)
        else:
            self.transformed_box.insert("1.0", "(Not required)")
        self.transformed_box.configure(state="disabled")

        text_for_translation = result.transformed_text if result.transformed_text else text
        translated = self._translate_text(
            text=text_for_translation,
            source_lang=result.language_code,
            target_lang=self.target_lang_var.get(),
        )
        self.translation_box.configure(state="normal")
        self.translation_box.delete("1.0", "end")
        self.translation_box.insert("1.0", translated)
        self.translation_box.configure(state="disabled")

        detected_native = self._translate_to_detected_language(
            original_text=text,
            detection=result,
        )
        self.detected_translation_box.configure(state="normal")
        self.detected_translation_box.delete("1.0", "end")
        self.detected_translation_box.insert("1.0", detected_native)
        self.detected_translation_box.configure(state="disabled")

    def _translate_to_detected_language(self, original_text: str, detection: DetectionResult) -> str:
        if detection.language_code == "unknown":
            return "(Detected language is unknown)"

        if detection.transformed_text:
            return detection.transformed_text

        translated = self._translate_text(
            text=original_text,
            source_lang="auto",
            target_lang=detection.language_code,
        )
        return translated

    def _translate_text(self, text: str, source_lang: str, target_lang: str) -> str:
        if target_lang == source_lang and source_lang != "auto":
            return text

        source = source_lang if source_lang != "unknown" else "auto"
        try:
            translated_text = GoogleTranslator(source=source, target=target_lang).translate(text)
            if not translated_text:
                return "(Translation unavailable)"
            return translated_text
        except Exception:
            return "(Translation unavailable for this language pair)"

    def on_clear(self) -> None:
        self.input_text.delete("1.0", "end")
        self.language_var.set("-")
        self.code_var.set("-")
        self.confidence_var.set("-")
        self.method_var.set("-")

        self.transformed_box.configure(state="normal")
        self.transformed_box.delete("1.0", "end")
        self.transformed_box.configure(state="disabled")

        self.translation_box.configure(state="normal")
        self.translation_box.delete("1.0", "end")
        self.translation_box.configure(state="disabled")

        self.detected_translation_box.configure(state="normal")
        self.detected_translation_box.delete("1.0", "end")
        self.detected_translation_box.configure(state="disabled")


if __name__ == "__main__":
    app = LanguageDetectorApp()
    app.mainloop()
