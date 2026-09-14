#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ROS service that matches a rectified RGB image against its thermal counterpart.

The odometry node sends one rectified mono8 pair per keyframe over /match_cross_spectral_pair and
receives the RGB/thermal correspondences it triangulates into stereo seeds. The learned matcher
(traced RoMa) runs in this separate process because a match takes longer than a keyframe interval.
"""

import os, sys, cv2, warnings, signal, threading, queue
import numpy as np
import rospy, torch
from cv_bridge import CvBridge, CvBridgeError

from dmvio.srv import (
    MatchCrossSpectralPair, MatchCrossSpectralPairRequest, MatchCrossSpectralPairResponse
)
from oddeye_matcher.load_model import load_roma_traced
from oddeye_matcher.service_probe import MATCH_SERVICE, live_matcher_uri

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

ROMA_COARSE_RES = 448       # must match the resolution of roma_traced_448_672.pt

# RoMa samples correspondences randomly (torch.multinomial / torch.randperm). The RNG is reset to
# this seed before every request so the same input always yields the same matches.
MATCH_RNG_SEED = 0


# Fieldscale: robust 16-bit thermal to 8-bit conversion (same algorithm as oddeye_ros/Fieldscale).

def _gridwise_min(image, grid=(4, 4)):
    ph, pw = image.shape[0] // grid[0], image.shape[1] // grid[1]
    return np.array([[image[ph*i:ph*(i+1), pw*j:pw*(j+1)].min()
                      for j in range(grid[1])] for i in range(grid[0])],
                    image.dtype)

def _gridwise_max(image, grid=(8, 8)):
    ph, pw = image.shape[0] // grid[0], image.shape[1] // grid[1]
    return np.array([[image[ph*i:ph*(i+1), pw*j:pw*(j+1)].max()
                      for j in range(grid[1])] for i in range(grid[0])],
                    image.dtype)

def _neighbor_cells(grid, cell, distance=1):
    """Neighbouring cell indices within `distance`, excluding the cell itself and out-of-grid cells."""
    h, w = grid.shape; x, y = cell
    return [(x+i, y+j) for i in range(-distance, distance+1) for j in range(-distance, distance+1)
            if (i or j) and 0 <= x+i < h and 0 <= y+j < w]

def _suppress_local_extrema(grid, distance, max_deviation, mode):
    """Clamp extremal cells that deviate from their neighbour mean by more than max_deviation."""
    if distance <= 0 or max_deviation <= 0: return grid
    for i, j in np.ndindex(grid.shape):
        neighbors = np.array([grid[n] for n in _neighbor_cells(grid, (i, j), distance)])
        if mode == 'max' and grid[i, j] >= neighbors.max():
            if grid[i, j] - neighbors.mean() > max_deviation:
                grid[i, j] = neighbors.mean() + max_deviation
        elif mode == 'min' and grid[i, j] <= neighbors.min():
            if neighbors.mean() - grid[i, j] > max_deviation:
                grid[i, j] = neighbors.mean() - max_deviation
    return grid

def _message_pass(grid, mode):
    """Keep the larger ('inc') or smaller ('dec') of each cell and its 3x3 mean."""
    mean = cv2.blur(grid.astype(np.float64), (3, 3), borderType=cv2.BORDER_REPLICATE)
    return np.maximum(mean, grid) if mode == 'inc' else np.minimum(mean, grid)

def _rescale_to_uint8(image, min_field, max_field):
    min_field, max_field = np.minimum(min_field, max_field), np.maximum(max_field, min_field)
    image = np.clip(image, min_field, max_field)
    span = (max_field - min_field)
    span[span < 1e-6] = 1e-6
    return ((image - min_field) / span * 255).astype(np.uint8)

class _Fieldscale:
    """Normalize a 16-bit thermal image to 8 bits using local min/max fields."""

    def __init__(self, max_deviation=150, min_deviation=50, iterations=4, gamma=1.0,
                 temporal_smoothing=True):
        self.max_deviation = max_deviation
        self.min_deviation = min_deviation
        self.iterations = iterations
        self.gamma = gamma
        self.temporal_smoothing = temporal_smoothing
        self.prev_min_field = self.prev_max_field = None

    def __call__(self, thermal_u16):
        min_grid, max_grid = _gridwise_min(thermal_u16), _gridwise_max(thermal_u16)
        max_grid = _suppress_local_extrema(max_grid, 2, self.max_deviation, 'max')
        max_grid = _suppress_local_extrema(max_grid, 2, self.min_deviation, 'min')
        for _ in range(self.iterations):
            min_grid = _message_pass(min_grid, 'dec');  max_grid = _message_pass(max_grid, 'inc')
        h, w = thermal_u16.shape[:2]
        min_field = cv2.resize(min_grid, (w, h)); max_field = cv2.resize(max_grid, (w, h))
        if self.temporal_smoothing and self.prev_min_field is not None:
            min_field = 0.1*min_field + 0.9*self.prev_min_field
            max_field = 0.1*max_field + 0.9*self.prev_max_field
        self.prev_min_field, self.prev_max_field = min_field, max_field
        thermal_u8 = _rescale_to_uint8(thermal_u16, min_field, max_field)
        if self.gamma and self.gamma > 0:
            thermal_u8 = (255*np.power(thermal_u8/255, self.gamma)).astype(np.uint8)
        return thermal_u8


class CrossSpectralMatcherService:
    """/match_cross_spectral_pair service: turns one image pair into RGB-thermal correspondences."""

    def __init__(self):
        rospy.init_node("rgb_thermal_matcher_service_fast")

        self.default_model = "roma"
        default_weights = os.path.join(os.path.dirname(os.path.realpath(__file__)),
                                       "..", "weights", "roma_traced_448_672.pt")
        weights_path = rospy.get_param("~weights", default_weights)

        self.matchers = {"roma": self._build_matcher(weights_path)}

        self.bridge = CvBridge()

        # Rectified pair: a correct match lies on (almost) the same row.
        self.use_y_filter = bool(rospy.get_param("~use_y_filter", True))
        self.max_y_diff_px = float(rospy.get_param("~y_diff_thresh", 3.0))

        # Upper bound on returned matches (0 = unlimited). When it applies, the most confident
        # matches are kept, spread evenly over an image grid.
        self.max_matches = int(rospy.get_param("~max_matches", 0))
        self.select_grid_shape = (int(rospy.get_param("~select_grid_rows", 12)),
                                  int(rospy.get_param("~select_grid_cols", 16)))

        # Thermal preprocessing
        self.fieldscale_enable = bool(rospy.get_param("~fs_enable", True))
        self.fieldscale_max_deviation = int(rospy.get_param("~fs_max_d", 150))
        self.fieldscale_min_deviation = int(rospy.get_param("~fs_min_d", 50))
        self.fieldscale_iterations = int(rospy.get_param("~fs_it", 4))
        self.fieldscale_gamma = float(rospy.get_param("~fs_gamma", 1.0))
        self.clahe_clip = float(rospy.get_param("~clahe_clip", 0.0))
        self._fieldscale = _Fieldscale(self.fieldscale_max_deviation, self.fieldscale_min_deviation,
                                       self.fieldscale_iterations, self.fieldscale_gamma,
                                       temporal_smoothing=True)

        queue_size = int(rospy.get_param("~max_queue", 4))
        self.request_queue = queue.Queue(maxsize=queue_size)
        threading.Thread(target=self.worker_loop, daemon=True, name="matcher_worker").start()

        # The service is advertised only after the warm-up, so clients never hit a cold model.
        self._run_warmup()
        rospy.Service(MATCH_SERVICE, MatchCrossSpectralPair, self.handle_match_request, buff_size=2 << 24)

        signal.signal(signal.SIGINT, lambda *_: rospy.signal_shutdown("Interrupted"))
        rospy.spin()

    @staticmethod
    def _empty_response():
        """Response for requests that produce no matches or cannot be processed."""
        return MatchCrossSpectralPairResponse(
            accepted=False,
            q_idx_rgb=[], mk1_x_rgb=[], mk1_y_rgb=[],
            q_idx_thm=[], mk1_x_thm=[], mk1_y_thm=[],
            mk0_x_rgb=[], mk0_y_rgb=[],
            mk0_x_thm=[], mk0_y_thm=[],
        )

    @staticmethod
    def _reset_match_rng():
        """Reset both the CUDA and the CPU generator used by RoMa's sampling to MATCH_RNG_SEED."""
        torch.manual_seed(MATCH_RNG_SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(MATCH_RNG_SEED)

    def _get_matcher(self, model_key):
        model_key = (model_key or self.default_model).lower()
        return self.matchers.get(model_key)

    def _to_bgr_pair(self, rgb_raw, thm_raw):
        """Convert received mono8/mono16 images to the BGR pair the matcher expects, or (None, None)."""
        if rgb_raw.dtype != np.uint8:
            return None, None
        if rgb_raw.ndim == 3 and rgb_raw.shape[2] == 3:
            rgb_bgr = rgb_raw
        elif rgb_raw.ndim == 2:
            rgb_bgr = cv2.cvtColor(rgb_raw, cv2.COLOR_GRAY2BGR)
        else:
            return None, None

        if thm_raw.dtype == np.uint16 and self.fieldscale_enable:
            thm_gray = self._fieldscale(thm_raw)
        elif thm_raw.dtype == np.uint8:
            if thm_raw.ndim == 2:
                thm_gray = thm_raw
            elif thm_raw.ndim == 3 and thm_raw.shape[2] == 3:
                thm_gray = cv2.cvtColor(thm_raw, cv2.COLOR_BGR2GRAY)
            else:
                return None, None
        else:
            return None, None

        if self.clahe_clip and self.clahe_clip > 0:
            clahe = cv2.createCLAHE(clipLimit=self.clahe_clip, tileGridSize=(8, 8))
            thm_gray = clahe.apply(thm_gray)

        thm_bgr = cv2.cvtColor(thm_gray, cv2.COLOR_GRAY2BGR)
        if rgb_bgr.shape[:2] != thm_bgr.shape[:2]:
            return None, None
        return rgb_bgr, thm_bgr

    def _run_warmup(self):
        """Run the model and the full match_pair path on mono8 images of the request size."""
        warmup_iters = int(rospy.get_param("~warmup_iters", 3))
        warmup_h = int(rospy.get_param("~warmup_h", 512))
        warmup_w = int(rospy.get_param("~warmup_w", 640))
        model_key = self.default_model

        matcher = self._get_matcher(model_key)
        if matcher is None:
            raise RuntimeError(f"warm-up failed: unknown default model '{model_key}'")

        rgb_mono = np.zeros((warmup_h, warmup_w), np.uint8)
        thm_mono = np.zeros((warmup_h, warmup_w), np.uint8)
        rgb_bgr, thm_bgr = self._to_bgr_pair(rgb_mono, thm_mono)
        if rgb_bgr is None:
            raise RuntimeError("warm-up failed: preprocessing produced invalid images")

        for _ in range(warmup_iters):
            matcher(rgb_bgr, thm_bgr)

        req = MatchCrossSpectralPairRequest()
        req.model = model_key
        req.rgb_image = self.bridge.cv2_to_imgmsg(rgb_mono, encoding="mono8")
        req.thermal_image = self.bridge.cv2_to_imgmsg(thm_mono, encoding="mono8")
        self.match_pair(req)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        rospy.loginfo("Matcher warm-up complete, serving %s", MATCH_SERVICE)

    def _filter_by_y_diff(self, pts_rgb, pts_thm, conf):
        if (not self.use_y_filter) or pts_rgb.shape[0] == 0:
            return pts_rgb, pts_thm, conf
        dy = np.abs(pts_rgb[:, 1] - pts_thm[:, 1])
        mask = dy < self.max_y_diff_px
        return pts_rgb[mask], pts_thm[mask], conf[mask]

    def _select_spread_matches(self, pts_rgb, pts_thm, conf, k, w, h):
        """Keep k matches by confidence, round-robin over grid cells so they cover the whole image.

        Matches are ranked by confidence inside each cell; all rank-1 matches are taken first, then
        rank-2, and so on until k are selected. Plain top-k tends to cluster in strongly textured
        regions, while triangulation benefits from matches spread over the image.
        """
        n = pts_rgb.shape[0]
        if k <= 0 or n <= k:
            return pts_rgb, pts_thm, conf

        rows, cols = self.select_grid_shape
        gy = np.clip((pts_rgb[:, 1] / max(h, 1) * rows).astype(np.int32), 0, rows - 1)
        gx = np.clip((pts_rgb[:, 0] / max(w, 1) * cols).astype(np.int32), 0, cols - 1)
        cell = gy * cols + gx

        # cell ascending, then confidence descending within a cell
        order = np.lexsort((-conf, cell))
        cell_sorted = cell[order]
        rank = np.arange(n) - np.searchsorted(cell_sorted, cell_sorted, side="left")

        # rank ascending, then confidence descending within a rank
        sel = order[np.lexsort((-conf[order], rank))][:k]
        return pts_rgb[sel], pts_thm[sel], conf[sel]

    def _build_matcher(self, weights_path):
        matcher = load_roma_traced(weights_path, coarse_res=ROMA_COARSE_RES)

        @torch.inference_mode()
        def run(rgb_bgr, thm_bgr):
            return matcher(rgb_bgr, thm_bgr, points=None)
        return run

    def handle_match_request(self, req: MatchCrossSpectralPairRequest):
        """Service callback: hand the request to the worker thread and wait for its result."""
        result_slot = [None]
        done_event = threading.Event()
        try:
            self.request_queue.put_nowait((req, result_slot, done_event))
        except queue.Full:
            rospy.logwarn("[match_cross_spectral_pair] queue full - drop")
            return self._empty_response()
        done_event.wait()
        return result_slot[0]

    def worker_loop(self):
        while not rospy.is_shutdown():
            try:
                req, result_slot, done_event = self.request_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            result_slot[0] = self.match_pair(req)
            done_event.set()

    def match_pair(self, req: MatchCrossSpectralPairRequest) -> MatchCrossSpectralPairResponse:
        resp = self._empty_response()

        model_key = (req.model or self.default_model).lower()
        matcher = self._get_matcher(model_key)
        if matcher is None:
            rospy.logerr("[match_cross_spectral_pair] unknown model '%s'", req.model)
            return resp

        try:
            rgb_raw = np.asarray(self.bridge.imgmsg_to_cv2(req.rgb_image, "passthrough"))
            thm_raw = np.asarray(self.bridge.imgmsg_to_cv2(req.thermal_image, "passthrough"))
        except CvBridgeError:
            return resp

        rgb_bgr, thm_bgr = self._to_bgr_pair(rgb_raw, thm_raw)
        if rgb_bgr is None:
            return resp

        self._reset_match_rng()
        match_out = matcher(rgb_bgr, thm_bgr)
        pts_rgb, pts_thm = match_out["mkpts0"], match_out["mkpts1"]
        if hasattr(pts_rgb, "cpu"):
            pts_rgb = pts_rgb.cpu().numpy()
            pts_thm = pts_thm.cpu().numpy()
        pts_rgb = np.asarray(pts_rgb, np.float32).reshape(-1, 2)
        pts_thm = np.asarray(pts_thm, np.float32).reshape(-1, 2)

        conf = match_out.get("mconf")
        if conf is None:
            conf = np.ones(pts_rgb.shape[0], np.float32)
        elif hasattr(conf, "cpu"):
            conf = conf.cpu().numpy()
        conf = np.asarray(conf, np.float32).reshape(-1)
        if conf.shape[0] != pts_rgb.shape[0]:
            conf = np.ones(pts_rgb.shape[0], np.float32)

        pts_rgb, pts_thm, conf = self._filter_by_y_diff(pts_rgb, pts_thm, conf)

        h, w = rgb_bgr.shape[:2]
        pts_rgb, pts_thm, conf = self._select_spread_matches(pts_rgb, pts_thm, conf,
                                                             self.max_matches, w, h)

        if pts_rgb.shape[0] == 0:
            return resp

        # mk0 is the RGB query point and mk1 its matched thermal point.
        resp.accepted = True
        resp.q_idx_rgb = list(range(pts_rgb.shape[0]))
        resp.mk0_x_rgb = pts_rgb[:, 0].tolist()
        resp.mk0_y_rgb = pts_rgb[:, 1].tolist()
        resp.mk1_x_rgb = pts_thm[:, 0].tolist()
        resp.mk1_y_rgb = pts_thm[:, 1].tolist()
        # Per-match confidence, one entry per match in the same order.
        resp.mconf_rgb = conf.tolist()
        return resp


if __name__ == "__main__":
    # Checked before rospy.init_node: registering a second node under the running matcher's name
    # would make the master shut the running matcher down.
    running_uri = live_matcher_uri()
    if running_uri is not None:
        print(f"[matcher] {MATCH_SERVICE} is already served at {running_uri}; "
              f"not starting another matcher.", flush=True)
        sys.exit(0)
    try:
        CrossSpectralMatcherService()
    except rospy.ROSInterruptException:
        pass
