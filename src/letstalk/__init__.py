"""Letstalk: real-time sign language recognition (ASL, then Bangla Sign Language)."""

import os as _os

# Windows Media Foundation camera backend: with hardware transforms on, opening
# the webcam took 9-30 s on the project laptop; off, 1.2 s at the same 30 fps.
# OpenCV reads this only when it is first imported, so it is set here, before
# any letstalk module imports cv2.
_os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
