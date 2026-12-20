"""Associate instruments detected in stage frames with tracked performers."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from .person_tracking import detection_box
from .types import PoseDetection


DEFAULT_MODEL = "google/owlv2-base-patch16-ensemble"
PROMPTS = {
    "guitarist": ("electric six string guitar", "acoustic guitar"),
    "bassist": ("bass guitar", "bass guitar with four strings", "upright double bass"),
    "drummer": ("drums", "drum kit with cymbals", "bass drum"),
    "keyboardist": ("electronic piano keyboard", "music synthesizer keyboard", "keyboard instrument"),
    "percussionist": ("conga drums", "bongo drums"),
    "saxophonist": ("saxophone",),
    "trumpeter": ("trumpet",),
    "trombonist": ("trombone",),
    "violinist": ("violin",),
    "vocalist": ("microphone", "handheld vocal microphone"),
}


@dataclass(frozen=True)
class InstrumentDetection:
    role: str
    box: np.ndarray
    score: float


class InstrumentDetector:
    def __init__(self, model_name: str, device: str):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.model_name = model_name
        self.device = device
        self.torch = torch
        self.processor = Owlv2Processor.from_pretrained(model_name)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_name, use_safetensors=True).to(device).eval()
        self.prompts = [prompt for options in PROMPTS.values() for prompt in options]

    def infer(self, frame: np.ndarray) -> list[InstrumentDetection]:
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=rgb, text=[self.prompts], return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
        # OWLv2 pads to a square on the right and bottom before resizing.
        center, size = np.hsplit(outputs.pred_boxes[0].cpu().numpy() * max(width, height), 2)
        boxes = np.c_[center - size / 2, center + size / 2].clip(0, [width, height, width, height])
        sizes = boxes[:, 2:] - boxes[:, :2]
        scores = outputs.logits[0].sigmoid().cpu().numpy()
        found = []
        offset = 0
        for role, prompts in PROMPTS.items():
            confidence = scores[:, offset:offset + len(prompts)].max(axis=1)
            offset += len(prompts)
            keep = np.flatnonzero((confidence >= .14) & (sizes.min(axis=1) >= 2))
            if not len(keep):
                continue
            xywh = np.c_[boxes[keep, :2], sizes[keep]]
            indices = cv2.dnn.NMSBoxes(xywh.tolist(), confidence[keep].tolist(), .14, .4)
            for index in np.asarray(indices, dtype=int).reshape(-1)[:12]:
                i = keep[index]
                found.append(InstrumentDetection(role, boxes[i], float(confidence[i])))
        return found


@lru_cache(maxsize=1)
def load_instrument_detector(model_name: str, device: str) -> InstrumentDetector:
    return InstrumentDetector(model_name, device)


def visible_points(person: PoseDetection, indices: tuple[int, ...]) -> np.ndarray:
    points = person.keypoints[list(indices)]
    valid = (person.scores[list(indices)] >= .3) & np.isfinite(points).all(axis=1)
    return points[valid]


def distance_to_box(points: np.ndarray, box: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.maximum(0, np.maximum(box[:2] - points, points - box[2:])), axis=1)


def association_score(person: PoseDetection, instrument: InstrumentDetection) -> float:
    box = instrument.box
    body = detection_box(person)
    scale = max(float((body[3] - body[1]) * .32), 1.)
    wrists = visible_points(person, (9, 10))
    if instrument.role == "vocalist":
        face = visible_points(person, (0,))
        at_face = 1. - distance_to_box(face, box)[0] / (.42 * scale) if len(face) else 0.
        in_hand = .85 - distance_to_box(wrists, box).min() / (.27 * scale) if len(wrists) else 0.
        return max(0., at_face, in_hand)

    torso = visible_points(person, (5, 6, 11, 12))
    if not len(torso):
        return 0.
    center = torso.mean(axis=0)
    if instrument.role == "drummer":
        # The visible drums can be below the seated player's hands and obscure the hips.
        box = box + scale * np.array([-.25, -.85, .25, 0])
        if not box[0] <= center[0] <= box[2] or box[3] <= center[1]:
            return 0.
        body_gap = distance_to_box(center[None, :], box)[0] / scale
        hand_gap = distance_to_box(wrists, box).min() / scale if len(wrists) else .6
        return max(0., 1. - .55 * hand_gap - .35 * body_gap)
    if not len(wrists):
        return 0.
    hand_gap = distance_to_box(wrists, box) / scale
    body_gap = distance_to_box(center[None, :], box)[0] / scale

    if instrument.role in {"keyboardist", "percussionist"}:
        # Kits and keyboards are normally in front of the torso and near the hands.
        if box[3] <= center[1] or not box[0] - .3 * scale <= center[0] <= box[2] + .3 * scale:
            return 0.
        cost = .65 * hand_gap.mean() + .35 * body_gap
    else:
        # One hand may be outside the box, but the instrument must also be near the body.
        cost = .55 * hand_gap.min() + .2 * hand_gap.mean() + .35 * body_gap
    return max(0., 1. - cost / .9)


def frame_role_scores(people: dict[str, PoseDetection | None],
                      instruments: list[InstrumentDetection]) -> dict[str, dict[str, float]]:
    scores: dict[str, dict[str, float]] = {name: {} for name, person in people.items() if person is not None}
    for instrument in instruments:
        matches = sorted(((association_score(people[name], instrument), name) for name in scores), reverse=True)
        if not matches:
            continue
        quality, name = matches[0]
        if quality < .4 or (len(matches) > 1 and quality - matches[1][0] < .12):
            continue
        combined = quality * instrument.score
        scores[name][instrument.role] = max(combined, scores[name].get(instrument.role, 0.))
    return scores


def summarize_roles(evidence: dict[str, list[dict[str, float]]]) -> tuple[list[str], dict]:
    """Require repeated evidence, preserving the anonymous ID when ambiguous."""
    primary_roles = []
    details = []
    for frames in evidence.values():
        candidates = {}
        for role in PROMPTS:
            votes = [frame[role] for frame in frames if frame.get(role, 0.) >= .12]
            if votes:
                candidates[role] = {"support": len(votes),
                                    "score": round(float(np.mean(votes) * np.sqrt(len(votes) / len(frames))), 3)}
        sustained = {role: value["score"] for role, value in candidates.items()
                     if value["support"] >= 2 and value["support"] / len(frames) >= .35}
        ranked = sorted(((score, role) for role, score in sustained.items() if role != "vocalist"), reverse=True)
        roles = []
        if ranked:
            score, role = ranked[0]
            alternative = ranked[1][0] if len(ranked) > 1 else 0.
            # The generic guitar prompts often also fire on bass guitars.
            margin = .4 if role == "guitarist" and "bassist" in sustained else .15
            if score - alternative >= max(.035, margin * score):
                roles.append(role)
        primary = roles[0] if roles else ("vocalist" if not ranked and "vocalist" in sustained else "unknown")
        if "vocalist" in sustained:
            roles.append("vocalist")
        primary_roles.append(primary)
        details.append({"primary": primary, "roles": roles, "confidence": sustained.get(primary),
                        "observed_frames": len(frames), "candidates": candidates})

    counts = Counter(primary_roles)
    used: Counter[str] = Counter()
    names = []
    for anonymous, role in zip(evidence, primary_roles):
        used[role] += 1
        if role == "unknown":
            names.append(anonymous)
        else:
            names.append(f"{role}_{used[role]:02d}" if counts[role] > 1 else role)
    return names, dict(zip(names, details))
