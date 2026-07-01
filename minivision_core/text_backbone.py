from typing import Tuple, Optional, List
import re

import torch
from torch import nn

try:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
except Exception:  # pragma: no cover
    AutoModelForSeq2SeqLM = None
    AutoTokenizer = None


class TextBackbone(nn.Module):
    """
    Wrapper around a small text encoder/decoder (e.g., Flan-T5-small).

    Week 2 goal:
      - Understand how text is tokenized and encoded.
      - Provide a simple encode_text() interface that returns text tokens.

    Week 7 upgrade:
      - Add generative mode for caption generation using Flan-T5.
      - Support OCR context injection into prompts.
    """

    def __init__(self, model_name: str = "google/flan-t5-small", device: str = "cpu"):
        super().__init__()
        self.device = device
        self.is_fallback = False
        self.model_name = model_name

        try:
            if AutoTokenizer is None or AutoModelForSeq2SeqLM is None:
                raise ImportError("transformers is not available")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
            self.hidden_size = int(self.model.config.d_model)
        except Exception:
            # Offline-safe fallback to keep the pipeline runnable.
            self.tokenizer = None
            self.model = None
            self.hidden_size = 256
            self.is_fallback = True
            self.embedding = nn.Embedding(2048, self.hidden_size)

        self.to(device)

    def encode_text(self, text: str, max_length: int = 64) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Tokenize and encode input text.

        Returns:
          input_ids: [1, L] token ids
          attention_mask: [1, L] mask
        """
        if self.is_fallback:
            words = text.lower().split()
            ids_list = [abs(hash(w)) % 2048 for w in words][:max_length]
            if not ids_list:
                ids_list = [0]
            pad_len = max_length - len(ids_list)
            ids = torch.tensor([ids_list + [0] * pad_len], dtype=torch.long, device=self.device)
            mask = torch.tensor([[1] * len(ids_list) + [0] * pad_len], dtype=torch.long, device=self.device)
            return ids, mask

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            max_length=max_length,
            truncation=True,
            padding="max_length",
        ).to(self.device)
        return inputs["input_ids"], inputs["attention_mask"]

    def encode_text_tokens(self, text: str, max_length: int = 64) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode text into token embeddings suitable for fusion.

        Returns:
          token_embeddings: [1, L, D]
          attention_mask:   [1, L]
        """
        input_ids, attention_mask = self.encode_text(text, max_length=max_length)

        if self.is_fallback:
            return self.embedding(input_ids), attention_mask.bool()

        enc = self.model.get_encoder()(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        return enc.last_hidden_state, attention_mask.bool()

    def generate_caption(
        self,
        visual_features: torch.Tensor,
        ocr_text: Optional[str] = None,
        max_length: int = 50,
        num_beams: int = 4,
        vocab: Optional[List[str]] = None,
    ) -> str:
        """
        Generate caption using smart vocabulary selection with OCR grounding.

        Week 7 Solution 2: Hybrid Smart Approach
        - Uses visual features to score caption phrases
        - Boosts scores based on OCR overlap
        - Injects OCR text into selected phrase
        - Works for new images beyond vocabulary

        Args:
            visual_features: [1, D] fused representation
            ocr_text: Optional OCR text to inject
            max_length: Max length (unused in vocab mode)
            num_beams: Beam width (unused in vocab mode)
            vocab: List of caption phrases to select from

        Returns:
            Generated caption string
        """
        # Offline-safe mode
        if self.is_fallback:
            return self._generate_with_flan_t5_fallback(visual_features, ocr_text, max_length, num_beams)

        # Build a visual scene hint from vocab scoring when available.
        scene_hint = "road scene"
        if vocab and len(vocab) > 1:
            try:
                phrase_scores = self._score_phrases_with_visual(visual_features, vocab)
                best_idx = int(torch.argmax(phrase_scores).item())
                scene_hint = vocab[best_idx]
            except Exception:
                scene_hint = "road scene"

        cleaned_ocr = self._clean_ocr_text(ocr_text)
        prompt = self._build_generation_prompt(scene_hint, cleaned_ocr)
        generated = self._generate_from_prompt(prompt, max_length=max_length, num_beams=num_beams)
        if generated:
            return generated

        # Last-resort phrase mode.
        if vocab and len(vocab) > 1:
            return self._select_and_inject_caption(visual_features, cleaned_ocr, vocab)
        return self._generate_with_flan_t5_fallback(visual_features, cleaned_ocr, max_length, num_beams)

    @staticmethod
    def _clean_ocr_text(ocr_text: Optional[str], max_tokens: int = 14) -> str:
        if not ocr_text:
            return ""
        tokens = re.split(r"\s+", ocr_text.strip())
        kept: List[str] = []
        seen: set[str] = set()
        for token in tokens:
            token = token.strip(".,;:!?()[]{}<>|/\\\"'`~")
            if len(token) < 2:
                continue
            if not any(ch.isalnum() for ch in token):
                continue
            key = token.lower()
            if key in seen:
                continue
            seen.add(key)
            kept.append(token)
            if len(kept) >= max_tokens:
                break
        return " ".join(kept)

    @staticmethod
    def _build_generation_prompt(scene_hint: str, cleaned_ocr: str) -> str:
        if cleaned_ocr:
            return (
                "Write one short caption for a UAE road image. "
                f"Scene hint: {scene_hint}. OCR keywords: {cleaned_ocr}. "
                "Use only relevant OCR words if they clearly match road signs, speed limits, or places. "
                "Avoid random numbers and noise."
            )
        return f"Write one short caption for a UAE road image. Scene hint: {scene_hint}."

    def _generate_from_prompt(self, prompt: str, max_length: int, num_beams: int) -> str:
        try:
            input_ids = self.tokenizer(
                prompt,
                return_tensors="pt",
                max_length=128,
                truncation=True,
            ).input_ids.to(self.device)
            with torch.no_grad():
                output_ids = self.model.generate(
                    input_ids,
                    max_length=max_length,
                    num_beams=num_beams,
                    early_stopping=True,
                    no_repeat_ngram_size=2,
                )
            return self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
        except Exception:
            return ""

    def _select_and_inject_caption(
        self,
        visual_features: torch.Tensor,
        ocr_text: Optional[str] = None,
        vocab: Optional[List[str]] = None,
    ) -> str:

        if vocab is None or len(vocab) == 0:
            return "a scene"

        # Step 1: Score phrases using visual similarity
        phrase_scores = self._score_phrases_with_visual(visual_features, vocab)

        # Step 2: Boost scores based on OCR overlap
        if ocr_text and ocr_text.strip():
            phrase_scores = self._boost_with_ocr(phrase_scores, ocr_text, vocab)

        # Step 3: Select top phrase
        best_idx = int(torch.argmax(phrase_scores))
        best_phrase = vocab[best_idx]

        # Step 4: Inject OCR if relevant
        if ocr_text and ocr_text.strip():
            best_phrase = self._inject_ocr_into_phrase(best_phrase, ocr_text)

        return best_phrase

    def _score_phrases_with_visual(
        self,
        visual_features: torch.Tensor,
        vocab: List[str],
    ) -> torch.Tensor:
        """Score phrases based on visual features similarity."""
        scores = []

        for phrase in vocab:
            try:
                # Encode phrase
                phrase_ids = self.tokenizer(
                    phrase,
                    return_tensors="pt",
                    max_length=32,
                    truncation=True,
                    padding=True,
                ).to(self.device)

                # Get phrase embedding
                with torch.no_grad():
                    phrase_output = self.model.encoder(phrase_ids.input_ids, attention_mask=phrase_ids.attention_mask)
                    phrase_embedding = phrase_output.last_hidden_state.mean(dim=1)

                # Cosine similarity with visual features
                visual_vec = visual_features
                if visual_vec.ndim == 1:
                    visual_vec = visual_vec.unsqueeze(0)
                score = torch.nn.functional.cosine_similarity(visual_vec, phrase_embedding, dim=-1)
                scores.append(score.item())
            except Exception:
                scores.append(0.0)

        return torch.tensor(scores, device=self.device)

    def _boost_with_ocr(
        self,
        phrase_scores: torch.Tensor,
        ocr_text: str,
        vocab: List[str],
    ) -> torch.Tensor:
        """Boost scores of phrases that match OCR content."""
        boosted_scores = phrase_scores.clone()
        ocr_words_lower = [w.lower() for w in ocr_text.split()]
        ocr_words_set = set(ocr_words_lower)

        for idx, phrase in enumerate(vocab):
            phrase_lower = phrase.lower()

            # Count how many OCR words appear in phrase
            matching_words = sum(1 for word in ocr_words_set if word in phrase_lower)

            # Check for partial matches (e.g., "Abu" in "Abu Dhabi")
            for ocr_word in ocr_words_lower:
                if len(ocr_word) > 3 and ocr_word in phrase_lower:
                    matching_words += 1

            if matching_words > 0:
                # Boost this phrase
                boost = min(0.5, matching_words * 0.15)  # Max 0.5 boost
                boosted_scores[idx] += boost

        return boosted_scores

    def _inject_ocr_into_phrase(self, phrase: str, ocr_text: str) -> str:
        """Inject OCR text into selected phrase intelligently."""
        ocr_words = [w.strip('.,;:!?()[]{}') for w in ocr_text.split() if len(w.strip('.,;:!?()[]{}')) > 2]

        if not ocr_words:
            return phrase

        # Extract key OCR terms (English words/proper nouns)
        key_terms = [w for w in ocr_words if any(c.isalpha() for c in w)][:3]

        if not key_terms:
            return phrase

        # Smart injection based on phrase pattern
        if "towards" in phrase or "on" in phrase or "E311" in ocr_text or "highway" in phrase:
            # Highway/road phrase: inject road name
            for term in key_terms:
                if term and len(term) > 2 and term[0].isupper():  # Proper noun
                    phrase = phrase.replace("highway", f"highway on {term}") if "highway" in phrase else phrase
                    phrase = phrase.replace("road", f"road to {term}") if "road" in phrase else phrase
                    break

        if "Abu Dhabi" in ocr_text or "Sharjah" in ocr_text:
            if "towards" not in phrase:
                for term in key_terms:
                    if term and len(term) > 4:
                        phrase += f" towards {term.lower()}"
                        break

        return phrase

    def _generate_with_flan_t5_fallback(
        self,
        visual_features: torch.Tensor,
        ocr_text: Optional[str] = None,
        max_length: int = 50,
        num_beams: int = 4,
    ) -> str:
        """Fallback: Generate using Flan-T5 directly."""
        if self.is_fallback:
            if ocr_text:
                return f"Scene with: {' '.join(ocr_text.split()[:5])}"
            return "A scene with visual content."

        if ocr_text and ocr_text.strip():
            prompt = f"Describe this. Text visible: {ocr_text[:100]}"
        else:
            prompt = "Describe this image."

        try:
            input_ids = self.tokenizer(
                prompt,
                return_tensors="pt",
                max_length=128,
                truncation=True,
            ).input_ids.to(self.device)

            with torch.no_grad():
                output_ids = self.model.generate(
                    input_ids,
                    max_length=max_length,
                    num_beams=num_beams,
                    early_stopping=True,
                    temperature=0.7,
                )

            caption = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
            return caption if caption else "A scene"
        except Exception:
            return "A scene"
