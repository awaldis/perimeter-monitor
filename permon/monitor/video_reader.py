"""
Threaded video stream reader for efficient frame capture.
Supports both video files and RTSP streams.

A background thread runs the video source's stages (receive, decode, crop,
convert; see video_source.py) and queues the cropped BGR images, so decoding
overlaps with detection in the main thread.
"""

import time
import threading
import traceback
from datetime import datetime
from queue import Queue, Empty

from permon.config import (
  CROP_X1, CROP_Y1, CROP_X2, CROP_Y2,
  READER_QUEUE_SIZE,
  FPS_DRAIN_FRAMES,
  FPS_MEASURE_FRAMES,
  RECONNECT_DELAY_SECONDS
)
from permon.monitor.timing import StageTimer
from permon.monitor.video_source import create_video_source, mask_credentials


class VideoStreamReader:
  """
  Threaded video stream reader that decouples frame capture from processing.
  Continuously reads frames in a background thread and stores them in a queue.
  """

  def __init__(self, src, queue_size=READER_QUEUE_SIZE, is_rtsp=False, rtsp_transport='tcp', timer=None):
    """
    Initialize the video stream reader.

    Args:
      src: Video source (file path or RTSP URL)
      queue_size: Maximum number of frames to buffer
      is_rtsp: Whether source is an RTSP stream
      rtsp_transport: 'tcp' or 'udp' for RTSP streams
      timer: StageTimer that records the reader-thread stage times
    """
    self.is_rtsp = is_rtsp
    self.timer = timer or StageTimer()
    self.source = create_video_source(
      src, (CROP_X1, CROP_Y1, CROP_X2, CROP_Y2), is_rtsp, rtsp_transport, self.timer
    )
    self.source.open()

    self.queue = Queue(maxsize=queue_size)
    self._thread = None
    self.stopped = False
    self.read_error = False
    self.reconnecting = False
    # Why the reader stopped, if an error stopped it (None at a normal end)
    self.failure = None
    self._last_error = None         # One-line form of the latest source error
    self._last_logged_error = None  # Its traceback is logged only once

    # Track frame arrival times to measure actual source FPS
    self.frame_intervals = []
    self.last_frame_time = None
    self.measured_fps = None

  def start(self):
    """Start the background thread for reading frames."""
    self._thread = threading.Thread(target=self._reader, daemon=True)
    self._thread.start()
    return self

  def _reader(self):
    """Background thread: run the read loop, recording why if it dies."""
    try:
      self._read_frames()
    except Exception as e:
      # Source errors are handled inside the loop, so this is a bug here.
      # read() then reports the failure instead of waiting forever.
      self.failure = self._log_error("Video reader stopped", e)
      self.read_error = True

  def _read_frames(self):
    """Read frames into the queue until stopped (or the end of a file)."""
    while not self.stopped:
      if not self.queue.full():
        self._last_error = None
        frame = self._call_source(self.source.read)
        frame_arrival_time = time.time()  # Timestamp AFTER read completes

        if frame is None:
          # For files a failed read means end of video - stop normally,
          # unless an error caused it.
          if not self.is_rtsp:
            self.failure = self._last_error
            self.read_error = True
            self.stopped = True
            return

          # For RTSP the server may have gone quiet (FFmpeg gives up after its
          # read timeout), or an error occurred. Reconnect instead of killing
          # the reader.
          if not self._reconnect():
            return
          continue

        # Measure actual frame intervals for FPS calculation
        if self.last_frame_time is not None:
          interval = frame_arrival_time - self.last_frame_time
          self.frame_intervals.append(interval)

          # Keep only last 30 intervals for running average
          if len(self.frame_intervals) > 30:
            self.frame_intervals.pop(0)

          # Calculate measured FPS after we have enough samples
          if len(self.frame_intervals) >= 10:
            avg_interval = sum(self.frame_intervals) / len(self.frame_intervals)
            self.measured_fps = 1.0 / avg_interval if avg_interval > 0 else None

        self.last_frame_time = frame_arrival_time
        self.queue.put((True, frame))
      else:
        # Queue is full, wait a bit before trying again
        time.sleep(0.001)

  def _reconnect(self):
    """
    Reopen the stream after a read failure, retrying until it comes back.

    Returns:
      True once reconnected, False if stop() was called while retrying.
    """
    self.reconnecting = True
    attempt = 0

    try:
      while not self.stopped:
        attempt += 1
        self._log(f"Stream read failed - reconnect attempt {attempt}")

        self._call_source(self.source.close)

        # Opening an RTSP URL can succeed while no data flows, so require an
        # actual frame before declaring the stream healthy again.
        if self._call_source(self.source.open) and self._call_source(self.source.read) is not None:
          self._log(f"Reconnected after {attempt} attempt(s)")
          # Don't let the outage gap skew the measured FPS
          self.last_frame_time = None
          return True

        self._log(f"Reconnect failed - retrying in {RECONNECT_DELAY_SECONDS:g}s")
        self._sleep_unless_stopped(RECONNECT_DELAY_SECONDS)

      return False
    finally:
      self.reconnecting = False

  def _call_source(self, method):
    """
    Call a source method, turning an unexpected error into a logged failure.

    Returns:
      The method's result, or None if it raised an exception
    """
    try:
      return method()
    except Exception as e:
      self._last_error = self._log_error("Video source error", e)
      return None

  def _log_error(self, context, error):
    """
    Log an exception; its full traceback only the first time it occurs.

    Returns:
      The one-line form of the error, e.g. "ValueError: ..."
    """
    summary = mask_credentials(traceback.format_exception_only(error)[-1].strip())
    if summary == self._last_logged_error:
      self._log(f"{context}: {summary} (repeated)")
    else:
      self._last_logged_error = summary
      details = "".join(traceback.format_exception(error)).rstrip()
      self._log(f"{context}:\n{mask_credentials(details)}")
    return summary

  def _sleep_unless_stopped(self, seconds):
    """Sleep in short slices so stop() stays responsive during a retry wait."""
    deadline = time.time() + seconds
    while not self.stopped and time.time() < deadline:
      time.sleep(0.1)

  def _log(self, message):
    """Print a timestamped reader message."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}")

  def read(self):
    """
    Get the next frame from the queue.

    Blocks while the reader is reconnecting, so a stream outage doesn't look
    like end-of-stream to the caller. Returns failure once the reader has
    stopped and the queue is empty, including when the reader thread has
    died, so the caller never waits forever.

    Returns:
      Tuple of (success, frame), where frame is the cropped BGR image
    """
    while True:
      # Decide whether the reader is done before checking the queue: a done
      # reader adds no more frames, so an empty queue then means the end
      thread_died = self._thread is not None and not self._thread.is_alive()
      if (self.stopped or self.read_error or thread_died) and self.queue.empty():
        return False, None
      try:
        # Use timeout to allow re-checking the stop condition
        return self.queue.get(timeout=0.5)
      except Empty:
        continue

  def qsize(self):
    """Return the number of frames currently in the queue."""
    return self.queue.qsize()

  def isOpened(self):
    """
    Check if the video source is opened.

    Reports True while reconnecting so callers looping on isOpened() keep
    waiting through an outage instead of treating it as end-of-stream.
    """
    if self.reconnecting:
      return True
    return self.source.is_open

  @property
  def width(self):
    """Full frame width, before cropping."""
    return self.source.width

  @property
  def height(self):
    """Full frame height, before cropping."""
    return self.source.height

  @property
  def fps(self):
    """Frame rate reported by the source metadata (0 if unknown)."""
    return self.source.fps

  @property
  def frame_count(self):
    """Total frames in a file source (0 if unknown)."""
    return self.source.frame_count

  def get_measured_fps(self):
    """
    Get the measured FPS based on actual frame arrival times.

    Returns:
      Measured FPS, or None if not enough samples yet.
    """
    return self.measured_fps

  def measure_fps(self, num_frames=FPS_MEASURE_FRAMES, drain_frames=FPS_DRAIN_FRAMES):
    """
    Measure actual source FPS before starting the reader thread.
    Must be called BEFORE start(). Drains any buffered frames first.

    Args:
      num_frames: Number of frames to measure over
      drain_frames: Number of frames to discard to clear buffers

    Returns:
      Measured FPS, or None if measurement failed
    """
    # Discard frames to clear any internal buffers
    print(f"  Discarding {drain_frames} frames to clear buffers...")
    for _ in range(drain_frames):
      if self.source.read() is None:
        return None

    # Now measure actual frame intervals
    print(f"  Measuring over {num_frames} frames...")
    intervals = []
    last_time = None

    for i in range(num_frames):
      frame = self.source.read()
      now = time.time()
      if frame is None:
        break
      if last_time is not None:
        intervals.append(now - last_time)
      last_time = now

    if len(intervals) < 2:
      return None

    avg_interval = sum(intervals) / len(intervals)
    self.measured_fps = 1.0 / avg_interval if avg_interval > 0 else None
    return self.measured_fps

  def stop(self):
    """Stop the background thread and release the video stream."""
    self.stopped = True
    # Wait for reader thread to finish before releasing stream
    # This prevents segfault from releasing stream while thread is reading
    if hasattr(self, '_thread') and self._thread.is_alive():
      self._thread.join(timeout=2.0)
      if self._thread.is_alive():
        # Still blocked on a silent stream; leave it to die with the process
        return
    self.source.close()
