import cv2
import numpy as np

class FramePacket:
    def __init__(self, color, depth=None):
        self.color = color
        self.depth = depth

class OpenCVCapture:
    def __init__(self, camera_index=None, video_path=None, camera_gst=None, width=640, height=360):
        if video_path:
            self.cap = cv2.VideoCapture(video_path)
        elif camera_gst:
            self.cap = cv2.VideoCapture(camera_gst, cv2.CAP_GSTREAMER)
        else:
            index = 0 if camera_index is None else camera_index
            self.cap = cv2.VideoCapture(index)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        if not self.cap.isOpened():
            raise RuntimeError("cant open camera bro")

    def read(self):
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return None
        return FramePacket(color=frame)

    def release(self):
        self.cap.release()
