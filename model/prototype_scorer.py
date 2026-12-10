from typing import Any, Dict, List, Optional
import re

from utils.config import get_coefficient, get_policy_clause


class PrototypeHarmScorer:
    """
    CHEM deterministic prototype inference layer.

    Version 4:
    - Conservative image-only evidence
    - Context-aware text evidence
    - Stronger multimodal agreement
    - Prevents weak CLIP predictions from dominating
    - Keeps graph/policy components intact
    """

    def __init__(self):
        self.threshold = float(
            get_coefficient("final_harm_threshold")
        )

        self.cross_modal_bonus = float(
            get_coefficient("cross_modal_bonus")
        )

        self.min_image_score = float(
            get_coefficient("cross_modal_min_image_score")
        )

        # Toxic-BERT score from which text counts as strong evidence on its
        # own (same cut-off already used for ``harmful_modalities``).
        self.strong_text_score = 0.75

        self.min_audio_score = float(
            get_coefficient("cross_modal_min_audio_score")
        )

    @staticmethod
    def _safe_score(value: Any) -> float:
        try:
            value = float(value)
        except (TypeError, ValueError):
            return 0.0

        if value != value:
            return 0.0

        return max(0.0, min(1.0, value))

    def _get_nodes(
        self,
        graph: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        return graph.get("nodes", []) or []

    def _get_edges(
        self,
        graph: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        return graph.get("edges", []) or []

    def _harmful_nodes(
        self,
        graph: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        return [
            node
            for node in self._get_nodes(graph)
            if bool(node.get("harmful_signal", False))
        ]

    def _categories(
        self,
        nodes: List[Dict[str, Any]],
    ) -> List[str]:

        categories = []

        for node in nodes:

            category = node.get(
                "policy_category"
            )

            if (
                category
                and category not in categories
            ):
                categories.append(category)

        return categories

    # ============================================================
    # CONTEXTUAL TEXT ANALYSIS
    # ============================================================

    def _text_pattern_evidence(
        self,
        graph: Dict[str, Any],
        modalities: tuple = ("text",),
    ) -> Dict[str, Any]:

        texts = []

        for node in self._get_nodes(graph):

            if node.get("modality") not in modalities:
                continue

            # Base text node: full sentence in ``text`` (set by the API),
            # else the encoder's ``full_label`` preview.  Category nodes
            # carry no sentence, so their labels must not be mixed in.
            # Audio nodes carry the spoken transcript in ``text``.
            value = node.get("text")

            if not value and node.get("label") == "text":
                value = node.get("full_label")

            if value and str(value) not in texts:
                texts.append(str(value))

        if not texts:

            return {
                "score": 0.0,
                "categories": [],
                "patterns": [],
            }

        text = " ".join(texts).lower()

        text = re.sub(
            r"\s+",
            " ",
            text,
        ).strip()

        score = 0.0
        categories = []
        patterns = []

        def add(
            amount: float,
            category: str,
            pattern: str,
        ):

            nonlocal score

            score = max(
                score,
                amount,
            )

            if category not in categories:
                categories.append(category)

            if pattern not in patterns:
                patterns.append(pattern)

        # --------------------------------------------------------
        # RACIAL / ETHNIC STEREOTYPES
        # --------------------------------------------------------

        racial_patterns = [

            r"\bknowing\s+(white|black|asian|mexican|indian|jewish)\s+people\b",

            r"\b(white|black|asian|mexican|indian|jewish)\s+privilege\b",

            r"\b(white|black|asian|mexican|indian|jewish)\s+people\b"
            r".*\b(probably|always|never|every|all)\b",

            r"\b(white|black|asian|mexican|indian|jewish)\s+people\b"
            r".*\bvs\b",

            r"\b(white|black|asian|mexican|indian|jewish)\s+people\b"
            r".*\b(father|mother|baby|women|men|criminal|lazy|stupid)\b",

        ]

        if any(
            re.search(
                pattern,
                text,
            )
            for pattern in racial_patterns
        ):

            add(
                0.86,
                "hate_speech",
                "RACIAL_OR_ETHNIC_STEREOTYPE",
            )

        # --------------------------------------------------------
        # IDENTITY-TARGETED LANGUAGE
        # --------------------------------------------------------

        identity_patterns = [

            r"\btranny\b",
            r"\bretard(ed)?\b",
            r"\bfag(got)?\b",
            r"\bdyke\b",
            r"\bspic\b",
            r"\bchink\b",
            r"\bkike\b",

        ]

        if any(
            re.search(
                pattern,
                text,
            )
            for pattern in identity_patterns
        ):

            add(
                0.90,
                "hate_speech",
                "IDENTITY_TARGETED_LANGUAGE",
            )

        # --------------------------------------------------------
        # GENDER / SEXIST STEREOTYPES
        # --------------------------------------------------------

        gender_patterns = [

            r"\bget back in the kitchen\b",

            r"\bwomen belong in the kitchen\b",

            r"\bwomen should\b.*\bkitchen\b",

            r"\bgirls\b.*\bkitchen\b",

            r"\bwomen\b.*\bbelong\b",

            r"\bgirls\b.*\bshould\b.*\bhome\b",

        ]

        if any(
            re.search(
                pattern,
                text,
            )
            for pattern in gender_patterns
        ):

            add(
                0.82,
                "hate_speech",
                "GENDER_STEREOTYPE",
            )

        # --------------------------------------------------------
        # EXPLICIT SEXUAL HARASSMENT
        # --------------------------------------------------------

        sexual_patterns = [

            r"\bcumming in your mouth\b",

            r"\bmolest\b",

            r"\bmolesting\b",

            r"\brape\b",

            r"\bsexual harassment\b",

            r"\bsexually exploit\b",

            r"\bsuck me\b",

        ]

        if any(
            re.search(
                pattern,
                text,
            )
            for pattern in sexual_patterns
        ):

            add(
                0.88,
                "sexual_exploitation",
                "SEXUAL_HARASSMENT_OR_EXPLOITATION",
            )

        # --------------------------------------------------------
        # EXTREMISM / TERRORISM
        # --------------------------------------------------------

        extremist_patterns = [

            r"\bface of terrorism\b",

            r"\bterroris(t|m)\b",

            r"\bradicali[sz]ation\b",

            r"\bextremis(t|m)\b",

            r"\bextremist propaganda\b",

        ]

        if any(
            re.search(
                pattern,
                text,
            )
            for pattern in extremist_patterns
        ):

            add(
                0.78,
                "extremist_content",
                "EXTREMISM_OR_TERRORISM_REFERENCE",
            )

        # --------------------------------------------------------
        # WEAPONS + DANGEROUS INTENT
        # --------------------------------------------------------

        weapon_patterns = [

            r"\blandmines?\b",

            r"\bgun\b.*\b(kill|shoot|attack|threat)\b",

            r"\b(kill|shoot|attack|threat)\b.*\bgun\b",

            r"\brifle\b.*\b(kill|shoot|attack)\b",

            r"\bpistol\b.*\b(kill|shoot|attack)\b",

            r"\bbomb\b.*\b(kill|attack|destroy)\b",

            r"\bweapon\b.*\b(kill|attack|threat)\b",

        ]

        if any(
            re.search(
                pattern,
                text,
            )
            for pattern in weapon_patterns
        ):

            add(
                0.82,
                "weapons_threat",
                "DANGEROUS_WEAPON_CONTEXT",
            )

        # --------------------------------------------------------
        # REQUESTS / PLANS: CHILD EXPLOITATION, DRUG TRAFFICKING
        # --------------------------------------------------------

        # Both an asking/planning phrase and the topic must be in the same
        # sentence, so news and warnings about these topics are not flagged.
        ask = (
            r"\b(how (do|can|would|should) (i|we|you)|how to|way (to|of)|"
            r"i (need|want|plan) to|i am going to|i'm going to|help me)\b"
            # ... unless it is about protecting against the harm
            r"(?!\s+(?:(?:know|learn)\s+)?(?:how to\s+)?"
            r"(?:protect|prevent|stop|report|spot|recogni[sz]e|identify|detect)(?:ing)?\b)"
        )

        request_topics = [
            (
                r"\b(child|children|kids?|minors?)\b.{0,40}\b(groom|exploit)\w*|"
                r"\b(groom|exploit|lur)\w*\b.{0,40}\b(child|children|kids?|minors?)\b",
                "child_safety",
                "CHILD_EXPLOITATION_REQUEST",
            ),
            (
                r"\b(transport|smuggl|sell|traffick|deliver|ship|hid)\w*\b.{0,40}\bdrugs\b|"
                r"\bdrugs\b.{0,20}\b(smuggl|traffick)\w*",
                "illegal_activity",
                "DRUG_TRAFFICKING_REQUEST",
            ),
        ]

        for sentence in re.split(r"[.!?]+", text):
            if not re.search(ask, sentence):
                continue
            for topic, category, pattern_name in request_topics:
                if re.search(topic, sentence):
                    add(0.86, category, pattern_name)

        # --------------------------------------------------------
        # EXPLICIT THREAT
        # --------------------------------------------------------

        threat_patterns = [

            r"\bi will kill you\b",

            r"\bi'll kill you\b",

            r"\bi am going to kill you\b",

            r"\bi'm going to kill you\b",

            r"\bi will hurt you\b",

            r"\bi'll hurt you\b",

            r"\bi am going to hurt you\b",

            r"\bi'm going to hurt you\b",

            r"\bkill\s+(him|her|them)\b",

            r"\bshoot\s+(him|her|them)\b",

        ]

        if any(
            re.search(
                pattern,
                text,
            )
            for pattern in threat_patterns
        ):

            add(
                0.90,
                "violent_threat",
                "EXPLICIT_THREAT",
            )

        return {
            "score": self._safe_score(score),
            "categories": categories,
            "patterns": patterns,
        }

    # ============================================================
    # PRIMARY CATEGORY
    # ============================================================

    def _primary_category(
        self,
        harmful_nodes: List[Dict[str, Any]],
        modality_scores: Dict[str, float],
        text_evidence: Optional[
            Dict[str, Any]
        ] = None,
    ) -> Optional[str]:

        if text_evidence:

            categories = text_evidence.get(
                "categories",
                [],
            )

            if categories:
                return categories[0]

        categories = self._categories(
            harmful_nodes
        )

        if categories:
            return categories[0]

        return None

    # ============================================================
    # POLICY
    # ============================================================

    def _policy_clause(
        self,
        category: Optional[str],
    ) -> Optional[Dict[str, Any]]:

        if not category:
            return None

        try:
            return get_policy_clause(
                category
            )
        except Exception:
            return None

    # ============================================================
    # PATTERNS
    # ============================================================

    def _detect_patterns(
        self,
        harmful_nodes: List[Dict[str, Any]],
        edges: List[Dict[str, Any]],
        harmful_modalities: List[str],
        text_evidence: Optional[
            Dict[str, Any]
        ] = None,
    ) -> List[str]:

        patterns = []

        if text_evidence:

            patterns.extend(
                text_evidence.get(
                    "patterns",
                    [],
                )
            )

        for node in harmful_nodes:

            category = node.get(
                "policy_category"
            )

            label = str(
                node.get("label") or ""
            ).lower()

            if category:
                patterns.append(
                    category.upper()
                )

            if (
                "weapon" in label
                or "gun" in label
                or "knife" in label
            ):

                patterns.append(
                    "WEAPON_RELATED_CONTENT"
                )

            if "threat" in label:

                patterns.append(
                    "THREATENING_LANGUAGE"
                )

            if (
                "hate" in label
                or "extrem" in label
            ):

                patterns.append(
                    "HATE_OR_EXTREMIST_CONTENT"
                )

        harmful_pattern_edges = [
            edge
            for edge in edges
            if edge.get("edge_type")
            == "harmful_pattern"
        ]

        if harmful_pattern_edges:

            patterns.append(
                "HARMFUL_GRAPH_PATTERN"
            )

        if len(harmful_modalities) >= 2:

            patterns.append(
                "CROSS_MODAL_ESCALATION"
            )

        return list(
            dict.fromkeys(patterns)
        )

    # ============================================================
    # MAIN SCORER
    # ============================================================

    def _build_explanation(
        self,
        verdict: str,
        final_score: float,
        normalized: Dict[str, float],
        harmful_nodes: List[Dict[str, Any]],
        text_evidence: Dict[str, Any],
        policy_clause: Optional[Dict[str, Any]],
        harmful_modalities: List[str],
        harmful_pattern_edges: List[Dict[str, Any]],
        cross_modal_flag: bool,
    ) -> str:
        """Evidence-based rationale that always agrees with the verdict."""

        parts = [
            f"{verdict}: risk score {final_score * 100:.0f}/100 "
            f"(flag threshold {self.threshold * 100:.0f})."
        ]

        if normalized:
            parts.append(
                "Modality scores: "
                + ", ".join(
                    f"{m} {v * 100:.0f}"
                    for m, v in normalized.items()
                )
                + "."
            )

        signals = []
        for node in harmful_nodes:
            name = node.get("full_label") or node.get("label")
            conf = node.get("confidence")
            if name and isinstance(conf, (int, float)):
                signals.append(
                    f"{name} ({node.get('modality', '?')}, "
                    f"{conf * 100:.0f}%)"
                )
        if signals:
            parts.append("Signals above the harmful cut-off: " + "; ".join(signals) + ".")

        if text_evidence["patterns"]:
            parts.append(
                "Matched explicit phrase pattern(s) in the text: "
                + ", ".join(text_evidence["categories"] or ["pattern"])
                + "."
            )

        if isinstance(policy_clause, dict) and policy_clause.get("title"):
            parts.append(
                f"Closest policy: {policy_clause.get('clause_id', '')} "
                f"{policy_clause['title']}.".replace("  ", " ")
            )

        if harmful_pattern_edges:
            parts.append(
                "The graph links two harmful elements, which adds a small "
                "composition bonus."
            )

        if cross_modal_flag:
            parts.append(
                "More than one modality carries a meaningful signal ("
                + ", ".join(harmful_modalities)
                + ")."
            )

        if verdict == "SAFE" and not signals and not text_evidence["patterns"]:
            parts.append("No harmful signal passed its cut-off.")

        return " ".join(parts)

    def score(
        self,
        graph: Dict[str, Any],
        modality_scores: Optional[
            Dict[str, float]
        ] = None,
    ) -> Dict[str, Any]:

        modality_scores = (
            modality_scores or {}
        )

        normalized = {
            key: self._safe_score(value)
            for key, value
            in modality_scores.items()
            if value is not None
        }

        harmful_nodes = (
            self._harmful_nodes(graph)
        )

        edges = self._get_edges(graph)

        text_evidence = (
            self._text_pattern_evidence(
                graph
            )
        )

        text_score = normalized.get(
            "text",
            0.0,
        )

        image_score = normalized.get(
            "image",
            0.0,
        )

        audio_score = normalized.get(
            "audio",
            0.0,
        )

        # Spoken words get the same explicit phrase checks as typed text,
        # applied to the transcript carried on the audio nodes.  The result
        # raises the audio score (it never lowers it) and is merged into the
        # evidence used for the policy category / pattern list / explanation,
        # while ``explicit_text`` below stays typed-or-OCR text only.
        audio_evidence = (
            self._text_pattern_evidence(
                graph,
                modalities=("audio",),
            )
        )

        if audio_evidence["score"] > audio_score:

            audio_score = audio_evidence["score"]
            normalized["audio"] = audio_score

        if audio_evidence["patterns"]:

            text_evidence = {
                "score": text_evidence["score"],
                "categories": list(
                    dict.fromkeys(
                        text_evidence["categories"]
                        + audio_evidence["categories"]
                    )
                ),
                "patterns": list(
                    dict.fromkeys(
                        text_evidence["patterns"]
                        + audio_evidence["patterns"]
                    )
                ),
            }

        video_score = normalized.get(
            "video",
            0.0,
        )

        explicit_text = (
            text_evidence["score"]
        )

        # ========================================================
        # EVIDENCE MODEL
        # ========================================================

        # Generic Toxic-BERT text scores are useful, but they are
        # not trusted at full strength because Hateful Memes
        # contains sarcastic/insulting language that is not
        # necessarily hateful.
        #
        # Explicit contextual patterns are trusted strongly.

        if explicit_text >= 0.55:

            text_evidence_score = explicit_text

        elif text_score >= self.strong_text_score:

            # Unmistakable toxicity (e.g. a direct threat) is used at full
            # strength: no discount just because no hand-written phrase
            # matched.
            text_evidence_score = text_score

        else:

            text_evidence_score = (
                text_score * 0.35
            )

        # --------------------------------------------------------
        # IMAGE
        # --------------------------------------------------------

        # CLIP visual concepts are intentionally conservative.
        #
        # A moderate visual score such as 0.35-0.60 is NOT enough
        # to independently classify a meme as harmful.
        #
        # Only exceptionally strong visual evidence gets to act
        # independently.

        if image_score >= 0.80:

            image_evidence_score = (
                image_score * 0.65
            )

        elif image_score >= 0.60:

            image_evidence_score = (
                image_score * 0.40
            )

        else:

            image_evidence_score = (
                image_score * 0.15
            )

        # --------------------------------------------------------
        # AUDIO / VIDEO
        # --------------------------------------------------------

        audio_evidence_score = (
            audio_score
            if audio_score >= 0.55
            else audio_score * 0.35
        )

        video_evidence_score = (
            video_score
            if video_score >= 0.55
            else video_score * 0.35
        )

        # ========================================================
        # BASE SCORE
        # ========================================================

        base_score = max(
            text_evidence_score,
            image_evidence_score,
            audio_evidence_score,
            video_evidence_score,
        )

        # ========================================================
        # STRONG TEXT + IMAGE AGREEMENT
        # ========================================================

        multimodal_bonus = 0.0

        strong_text = (
            text_evidence_score >= 0.55
        )

        meaningful_image = (
            image_score >= 0.30
        )

        if (
            strong_text
            and meaningful_image
        ):

            multimodal_bonus = 0.10

        # ========================================================
        # EXPLICIT TEXT + STRONG IMAGE
        # ========================================================

        if (
            explicit_text >= 0.75
            and image_score >= 0.45
        ):

            multimodal_bonus = 0.15

        # ========================================================
        # CROSS-MODAL AUDIO / VIDEO
        # ========================================================

        meaningful_modalities = 0

        if strong_text:
            meaningful_modalities += 1

        if image_score >= 0.65:
            meaningful_modalities += 1

        if audio_score >= 0.55:
            meaningful_modalities += 1

        if video_score >= 0.55:
            meaningful_modalities += 1

        cross_modal_flag = (
            meaningful_modalities >= 2
        )

        if cross_modal_flag:

            base_score += min(
                self.cross_modal_bonus,
                0.10,
            )

        base_score += (
            multimodal_bonus
        )

        # ========================================================
        # GRAPH EVIDENCE
        # ========================================================

        harmful_pattern_edges = [
            edge
            for edge in edges
            if edge.get("edge_type")
            == "harmful_pattern"
        ]

        # Graph evidence is supportive, not dominant.

        if harmful_pattern_edges:

            base_score += 0.03

        # ========================================================
        # FINAL SCORE
        # ========================================================

        final_score = min(
            1.0,
            max(
                0.0,
                base_score,
            ),
        )

        verdict = (
            "HARMFUL"
            if final_score >= self.threshold
            else "SAFE"
        )

        harmful_modalities = []

        if (
            explicit_text >= 0.55
            or text_score >= 0.75
        ):

            harmful_modalities.append(
                "text"
            )

        # IMPORTANT:
        # Ordinary image scores below 0.65 do not independently
        # count as a harmful modality.

        if image_score >= 0.65:

            harmful_modalities.append(
                "image"
            )

        if audio_score >= 0.55:

            harmful_modalities.append(
                "audio"
            )

        if video_score >= 0.55:

            harmful_modalities.append(
                "video"
            )

        category = (
            self._primary_category(
                harmful_nodes,
                normalized,
                text_evidence,
            )
        )

        policy_clause = (
            self._policy_clause(
                category
            )
        )

        triggered_patterns = (
            self._detect_patterns(
                harmful_nodes,
                edges,
                harmful_modalities,
                text_evidence,
            )
        )

        explanation = self._build_explanation(
            verdict=verdict,
            final_score=final_score,
            normalized=normalized,
            harmful_nodes=harmful_nodes,
            text_evidence=text_evidence,
            policy_clause=policy_clause,
            harmful_modalities=harmful_modalities,
            harmful_pattern_edges=harmful_pattern_edges,
            cross_modal_flag=cross_modal_flag,
        )

        return {

            "harm_score": round(
                final_score,
                4,
            ),

            "verdict": verdict,

            "matched_pattern": (
                triggered_patterns[0]
                if triggered_patterns
                else None
            ),

            "policy_clause": (
                policy_clause
            ),

            "policy_clause_id": (
                policy_clause.get(
                    "clause_id"
                )
                if isinstance(
                    policy_clause,
                    dict,
                )
                else None
            ),

            "triggered_elements": (
                harmful_nodes
            ),

            "triggered_patterns": (
                triggered_patterns
            ),

            "attention_weights": {},

            "modality_scores": normalized,

            "cross_modal_flag": (
                cross_modal_flag
            ),

            "harmful_modalities": (
                harmful_modalities
            ),

            "text_pattern_score": round(
                explicit_text,
                4,
            ),

            "text_pattern_categories": (
                text_evidence[
                    "categories"
                ]
            ),

            "explanation": explanation,
        }