"""Handover five-phase observation-only classifier.

This module does not publish robot commands and does not choose VLA conditions.
The visual backbone and classifier were trained/evaluated offline; live input
preprocessing and recovery distribution still require separate validation.
"""
from pathlib import Path
import hashlib
import numpy as np

CLASSES = ('P0', 'P1', 'P2', 'P3', 'P4')
CAMERAS = ('observation.images.head_cam_h', 'observation.images.wrist_cam_l', 'observation.images.wrist_cam_r')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


class HandoverMonitor:
    def __init__(self, head, weights, expected_weights_sha256):
        import torch
        from torchvision.models import resnet18
        # This runs in the controller process, not the separate VLA service.
        # Excessive CPU thread fan-out can exceed the observation freshness limit.
        torch.set_num_threads(1)
        self.torch = torch
        self.weights = str(Path(weights).resolve(strict=True))
        if sha256(self.weights) != expected_weights_sha256:
            raise ValueError('ResNet weight hash differs from training')
        with np.load(head, allow_pickle=False) as data:
            self.mean = data['mean'].astype(np.float64)
            self.scale = data['scale'].astype(np.float64)
            self.coef = data['coef'].astype(np.float64)
            self.intercept = data['intercept'].astype(np.float64)
        if self.mean.shape != (1552,) or self.scale.shape != (1552,) or self.coef.shape != (5, 1552) or self.intercept.shape != (5,):
            raise ValueError('Unexpected Handover probe dimensions')
        if not all(np.isfinite(x).all() for x in (self.mean, self.scale, self.coef, self.intercept)) or not (self.scale > 0).all():
            raise ValueError('Invalid Handover probe')
        self.model = resnet18(weights=None)
        self.model.load_state_dict(torch.load(self.weights, map_location='cpu', weights_only=True), strict=True)
        self.model.fc = torch.nn.Identity()
        self.model.eval()

    def predict_features(self, feature):
        x = np.asarray(feature, dtype=np.float64).reshape(-1)
        if x.shape != (1552,) or not np.isfinite(x).all():
            raise ValueError('Expected finite 1552-dimensional monitor input')
        scores = self.coef @ ((x - self.mean) / self.scale) + self.intercept
        scores -= scores.max()
        probs = np.exp(scores); probs /= probs.sum()
        if not np.isfinite(probs).all():
            raise ValueError('Non-finite phase probabilities')
        return dict(zip(CLASSES, map(float, probs)))

    def predict(self, observation):
        from PIL import Image
        torch = self.torch
        images = []
        for key in CAMERAS:
            image = observation[key]
            if hasattr(image, 'detach'):
                image = image.detach().cpu().numpy()
            image = np.asarray(image)
            if image.ndim == 4 and image.shape[0] == 1:
                image = image[0]
            if image.ndim == 3 and image.shape[0] == 3 and image.shape[-1] != 3:
                image = image.transpose(1, 2, 0)
            if image.ndim != 3 or image.shape[2] != 3 or not np.isfinite(image).all():
                raise ValueError('Invalid camera image: ' + key)
            if np.issubdtype(image.dtype, np.floating):
                if image.min() < 0 or image.max() > 1:
                    raise ValueError('Floating camera image must be in [0,1]')
                image = np.rint(image * 255).astype(np.uint8)
            elif image.dtype != np.uint8:
                raise ValueError('Camera image must be uint8 or float [0,1]')
            image = np.asarray(Image.fromarray(image).resize((224, 224), Image.Resampling.BICUBIC)).copy()
            images.append(image)
        state = observation['observation.state']
        if hasattr(state, 'detach'):
            state = state.detach().cpu().numpy()
        state = np.asarray(state, np.float32).reshape(-1)
        if state.shape != (16,) or not np.isfinite(state).all():
            raise ValueError('Expected finite 16-dimensional measured state')
        x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255
        mean = torch.tensor([.485, .456, .406])[None, :, None, None]
        std = torch.tensor([.229, .224, .225])[None, :, None, None]
        with torch.inference_mode():
            visual = self.model((x - mean) / std).flatten(1).numpy().reshape(-1)
        return self.predict_features(np.r_[visual, state])


class PhaseGate:
    """Require repeated distinct confident observations for phase transitions."""
    def __init__(self, confidence=.94, stable_frames=3):
        if not 0 < confidence <= 1 or type(stable_frames) is not int or stable_frames < 1:
            raise ValueError('Invalid progress gate settings')
        self.confidence, self.stable_frames = confidence, stable_frames
        self.phase = None
        self.candidate = None
        self.count = 0
        self.last_frame = None
        self.force_once = False

    def after_recovery(self):
        self.phase, self.candidate, self.count = 'P2', None, 0
        self.last_frame, self.force_once = None, True

    def observe(self, probabilities, frame_stamp):
        if set(probabilities) != set(CLASSES) or not np.isfinite(frame_stamp):
            raise ValueError('Invalid progress observation')
        values = np.asarray([probabilities[k] for k in CLASSES], dtype=float)
        if not np.isfinite(values).all() or (values < 0).any() or abs(values.sum()-1) > 1e-4:
            raise ValueError('Invalid progress probabilities')
        if self.force_once:
            self.force_once = False
            self.last_frame = float(frame_stamp)
            return self.phase
        predicted = CLASSES[int(values.argmax())]
        if self.last_frame is not None and frame_stamp <= self.last_frame:
            return None
        self.last_frame = float(frame_stamp)
        # The gate never uses a low-confidence, backward, or skipped stage to move.
        if values.max() < self.confidence or (self.phase is None and predicted != 'P0'):
            self.candidate, self.count = None, 0
            return None
        if self.phase is not None:
            change = CLASSES.index(predicted) - CLASSES.index(self.phase)
            if change < 0 or change > 1:
                self.candidate, self.count = None, 0
                return None
            if change == 0:
                self.candidate, self.count = None, 0
                return self.phase
        if predicted != self.candidate:
            self.candidate, self.count = predicted, 1
        else:
            self.count += 1
        if self.count < self.stable_frames:
            return None
        self.phase = predicted
        self.candidate, self.count = None, 0
        return self.phase
