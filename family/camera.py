"""One photo from a USB webcam, through v4l2-ctl. No OpenCV needed."""
import subprocess
import threading


class CameraError(Exception):
    pass


class Camera:
    def __init__(self, device="/dev/video0", size=(1280, 720), skip=15, timeout=8):
        self.device, self.timeout = device, timeout
        width, height = size
        # The first frames are dark while the webcam settles its exposure, so skip them.
        self.command = [
            "v4l2-ctl", "-d", device,
            f"--set-fmt-video=width={width},height={height},pixelformat=MJPG",
            "--stream-mmap=3", f"--stream-skip={skip}", "--stream-count=1", "--stream-to=-"]
        self.lock = threading.Lock()

    def shoot(self):
        """Return one JPEG as bytes."""
        with self.lock:
            try:
                done = subprocess.run(self.command, capture_output=True, timeout=self.timeout)
            except FileNotFoundError:
                raise CameraError("v4l2-ctl is not installed") from None
            except subprocess.TimeoutExpired:
                raise CameraError(f"{self.device} gave no picture in {self.timeout} s") from None
        start = done.stdout.find(b"\xff\xd8")
        if done.returncode or start < 0:
            reason = done.stderr.decode(errors="replace").strip()[-200:] or "no picture"
            raise CameraError(f"{self.device}: {reason}")
        return done.stdout[start:]
