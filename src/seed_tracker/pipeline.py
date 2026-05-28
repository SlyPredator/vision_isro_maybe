import cv2
import numpy as np
import time

from .config import TrackingConfig
from .seeds import SeedTemplate


class DetectionResult:
    def __init__(self, seed_name, bbox_xywh, score, inliers):
        self.seed_name = seed_name
        self.bbox_xywh = bbox_xywh
        self.score = score
        self.inliers = inliers

class TrackingResult:
    def __init__(self, found, bbox_xywh, state, fps, seed_name, score=0.0, inliers=0):
        self.found = found
        self.bbox_xywh = bbox_xywh
        self.state = state
        self.fps = fps
        self.seed_name = seed_name
        self.score = score
        self.inliers = inliers


def clamp_bbox(bbox, width, height):
    x, y, w, h = bbox
    x1 = max(0, int(round(x)))
    y1 = max(0, int(round(y)))
    x2 = min(width - 1, int(round(x + w)))
    y2 = min(height - 1, int(round(y + h)))
    w2 = x2 - x1
    h2 = y2 - y1
    if w2 < 8 or h2 < 8:
        return None
    return (x1, y1, w2, h2)


def expand_roi(bbox, frame_shape, scale):
    frame_h, frame_w = frame_shape[:2]
    x, y, w, h = bbox
    cx = x + w / 2.0
    cy = y + h / 2.0
    nw = w * scale
    nh = h * scale
    nx = max(0, int(round(cx - nw / 2.0)))
    ny = max(0, int(round(cy - nh / 2.0)))
    nx2 = min(frame_w, int(round(cx + nw / 2.0)))
    ny2 = min(frame_h, int(round(cy + nh / 2.0)))
    return nx, ny, max(8, nx2 - nx), max(8, ny2 - ny)


def create_tracker(name):
    t_name = name.lower()
    
    if t_name == "mosse":
        try:
            return cv2.legacy.TrackerMOSSE_create()
        except:
            return cv2.TrackerMOSSE_create()
    elif t_name == "kcf":
        try:
            return cv2.legacy.TrackerKCF_create()
        except:
            return cv2.TrackerKCF_create()
    elif t_name == "csrt":
        try:
            return cv2.legacy.TrackerCSRT_create()
        except:
            return cv2.TrackerCSRT_create()
    else:
        print("bad tracker name")
        return None


class SeedTrackerPipeline:
    def __init__(self, seeds, config):
        self.seeds = seeds
        self.config = config
        self.orb = cv2.ORB_create(
            nfeatures=config.max_features,
            fastThreshold=config.fast_threshold,
            scoreType=cv2.ORB_FAST_SCORE,
        )
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self.tracker = None
        self.current_bbox = None
        self.current_seed_name = None
        self.frame_index = 0
        self.lost_frames = 0
        self.last_tick = time.perf_counter()

    def _frame_fps(self):
        now = time.perf_counter()
        elapsed = now - self.last_tick
        self.last_tick = now
        if elapsed <= 0.0:
            return 0.0
        return 1.0 / elapsed

    def _detect_on_region(self, frame_bgr, roi_xywh=None):
        if roi_xywh is None:
            roi_x, roi_y, roi_w, roi_h = 0, 0, frame_bgr.shape[1], frame_bgr.shape[0]
        else:
            roi_x, roi_y, roi_w, roi_h = roi_xywh

        crop = frame_bgr[roi_y : roi_y + roi_h, roi_x : roi_x + roi_w]
        if crop.size == 0:
            return None

        if self.config.acquisition_scale != 1.0:
            scaled = cv2.resize(
                crop,
                None,
                fx=self.config.acquisition_scale,
                fy=self.config.acquisition_scale,
                interpolation=cv2.INTER_AREA,
            )
        else:
            scaled = crop

        frame_gray = cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY)
        frame_keypoints, frame_descriptors = self.orb.detectAndCompute(frame_gray, None)
        if frame_descriptors is None or len(frame_keypoints) < self.config.min_match_count:
            return None

        best = None
        scale = 1.0 / self.config.acquisition_scale

        for seed in self.seeds:
            knn_matches = self.matcher.knnMatch(seed.descriptors, frame_descriptors, k=2)
            good_matches = []
            for pair in knn_matches:
                if len(pair) != 2:
                    continue
                m, n = pair
                if m.distance < self.config.match_ratio * n.distance:
                    good_matches.append(m)

            if len(good_matches) < self.config.min_match_count:
                continue

            src_pts = np.float32([seed.keypoints[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([frame_keypoints[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            homography, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 4.0)
            if homography is None or mask is None:
                continue

            inliers = int(mask.ravel().sum())
            if inliers < self.config.min_inliers:
                continue

            projected = cv2.perspectiveTransform(seed.corners, homography).reshape(-1, 2)
            x, y, w, h = cv2.boundingRect(projected.astype(np.float32))
            x = roi_x + int(round(x * scale))
            y = roi_y + int(round(y * scale))
            w = int(round(w * scale))
            h = int(round(h * scale))
            bbox = clamp_bbox((x, y, w, h), frame_bgr.shape[1], frame_bgr.shape[0])
            if bbox is None:
                continue

            score = inliers / max(len(good_matches), 1)
            candidate = DetectionResult(seed_name=seed.name, bbox_xywh=bbox, score=score, inliers=inliers)
            if best is None or candidate.inliers > best.inliers or (
                candidate.inliers == best.inliers and candidate.score > best.score
            ):
                best = candidate

        return best

    def _init_tracker(self, frame_bgr, bbox_xywh):
        self.tracker = create_tracker(self.config.tracker_name)
        self.tracker.init(frame_bgr, tuple(float(v) for v in bbox_xywh))
        self.current_bbox = bbox_xywh

    def _reacquire(self, frame_bgr, local_first):
        if local_first and self.current_bbox is not None:
            local_roi = expand_roi(self.current_bbox, frame_bgr.shape[:2], self.config.local_search_scale)
            detection = self._detect_on_region(frame_bgr, local_roi)
            if detection is not None:
                return detection
        return self._detect_on_region(frame_bgr, None)

    def process(self, frame_bgr):
        self.frame_index += 1
        fps = self._frame_fps()
        should_reacquire = False

        if self.tracker is not None and self.current_bbox is not None:
            ok, bbox = self.tracker.update(frame_bgr)
            if ok:
                clamped = clamp_bbox(bbox, frame_bgr.shape[1], frame_bgr.shape[0])
                if clamped is not None:
                    self.current_bbox = clamped
                    state = "tracking"
                else:
                    ok = False
            if not ok:
                self.lost_frames += 1
                self.tracker = None
                state = "lost"
                should_reacquire = True
            else:
                state = "tracking"
        else:
            state = "searching"
            should_reacquire = True

        if self.current_bbox is None or self.frame_index % self.config.reacquire_interval == 0 or self.lost_frames > 0:
            should_reacquire = True

        if should_reacquire:
            detection = self._reacquire(frame_bgr, local_first=self.current_bbox is not None)
            if detection is not None:
                self.current_seed_name = detection.seed_name
                self.current_bbox = detection.bbox_xywh
                self._init_tracker(frame_bgr, detection.bbox_xywh)
                self.lost_frames = 0
                return TrackingResult(
                    found=True,
                    bbox_xywh=detection.bbox_xywh,
                    state="acquired" if state != "tracking" else "tracking+reacquired",
                    fps=fps,
                    seed_name=detection.seed_name,
                    score=detection.score,
                    inliers=detection.inliers,
                )

        if self.current_bbox is not None and self.tracker is not None:
            return TrackingResult(
                found=True,
                bbox_xywh=self.current_bbox,
                state=state,
                fps=fps,
                seed_name=self.current_seed_name,
            )

        if self.lost_frames > self.config.max_lost_frames:
            self.current_bbox = None
            self.current_seed_name = None

        return TrackingResult(
            found=False,
            bbox_xywh=None,
            state="searching" if self.current_bbox is None else "lost",
            fps=fps,
            seed_name=self.current_seed_name,
        )

    def draw_overlay(self, frame_bgr, result):
        canvas = frame_bgr.copy()
        if result.found and result.bbox_xywh is not None:
            x, y, w, h = result.bbox_xywh
            cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 255, 0), 2)
            label = f"{result.seed_name or 'target'} | {result.state}"
            cv2.putText(canvas, label, (x, max(24, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            cv2.putText(canvas, "searching", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        stats = f"FPS {result.fps:5.1f}"
        if result.inliers:
            stats += f" | inliers {result.inliers}"
        if result.score:
            stats += f" | score {result.score:.2f}"
        cv2.putText(canvas, stats, (16, canvas.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        return canvas
