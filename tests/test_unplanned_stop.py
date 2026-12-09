"""The monitor reports a stop it didn't plan on screen and by Telegram."""

from permon.monitor.cli import report_unplanned_stop
from permon.monitor.telegram_alert import TelegramAlerter


def test_unplanned_stop_is_reported_without_credentials(capsys):
  alerter = TelegramAlerter("token", "chat", [], {})
  sent = []
  alerter._send_message = sent.append

  report_unplanned_stop("could not open rtsp://user:secret@camera/stream", alerter)

  output = capsys.readouterr().out
  assert "ERROR: Monitor stopped by itself: could not open rtsp://***@camera/stream" in output
  assert len(sent) == 1
  assert sent[0].startswith("Perimeter Monitor STOPPED")
  assert "rtsp://***@camera/stream" in sent[0] and "secret" not in sent[0]


def test_disabled_alerter_sends_nothing(capsys):
  alerter = TelegramAlerter(None, None, [], {})
  sent = []
  alerter._send_message = sent.append
  report_unplanned_stop("the video reader stopped", alerter)
  assert sent == []
  report_unplanned_stop("the video reader stopped", None)
  assert "the video reader stopped" in capsys.readouterr().out
