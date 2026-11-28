import cv2


def open_video(video_path):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise IOError(f"Could not open video: {video_path}")

    success, _ = capture.read()
    if not success:
        capture.release()
        raise IOError(
            f"Video opened but no frames could be decoded: {video_path}"
        )
    if not capture.set(cv2.CAP_PROP_POS_FRAMES, 0):
        capture.release()
        raise IOError(f"Could not rewind video after validation: {video_path}")

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    return capture, max(frame_count, 1), fps
