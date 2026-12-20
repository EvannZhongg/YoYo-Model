"""Single-frame YOLO prediction for a fixed-resolution video."""

import logging

import torch
from ultralytics.models.yolo.detect import DetectionPredictor


class VideoDetectionPredictor(DetectionPredictor):
    """Replay the CUDA forward only. NMS and coordinate scaling stay frame-specific."""

    cuda_graph = None
    _graph_shape = None

    def inference(self, im):
        if not im.is_cuda:
            return super().inference(im)
        if self._graph_shape is None:
            self._graph_shape = im.shape
            try:
                with torch.cuda.device(im.device):
                    self.cuda_graph = torch.cuda.make_graphed_callables(super().inference, (im,))
            except RuntimeError as exc:
                logging.getLogger(__name__).warning("YOLO CUDA graph unavailable: %s", exc)
        if im.shape != self._graph_shape:
            # A resolution change can replace the detection head's cached anchors.
            self.cuda_graph = None
        if self.cuda_graph is None:
            return super().inference(im)
        return self.cuda_graph(im)
