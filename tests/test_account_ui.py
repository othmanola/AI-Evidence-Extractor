import ast
import base64
import inspect
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import urllib.parse
import unittest
from unittest.mock import Mock, patch
import zipfile

import app
import account_client


def _nested_code_constants(code):
    for value in code.co_consts:
        yield value
        if hasattr(value, "co_consts"):
            yield from _nested_code_constants(value)


class AccountUiTests(unittest.TestCase):
    def test_realtime_pipeline_uses_one_isolated_model_and_annotates_frames(self):
        class FakeBox:
            cls = [0]
            conf = [0.87]
            xyxy = [app.np.array([2.0, 3.0, 18.0, 20.0])]

        model = SimpleNamespace(
            names={0: "Firearm"},
            predict=Mock(return_value=[SimpleNamespace(boxes=[FakeBox()])]),
        )
        pipeline = app.RealtimeDetectionPipeline()
        frame = app.np.zeros((32, 32, 3), dtype=app.np.uint8)
        with tempfile.TemporaryDirectory() as temp_dir:
            weights = Path(temp_dir) / "single.pt"
            weights.write_bytes(b"test model")
            with (
                patch.object(app, "YOLO", return_value=model) as load_model,
                patch.object(app.torch.cuda, "is_available", return_value=False),
                patch.object(
                    app.Ensemble, "get",
                    side_effect=AssertionError("real-time must not use the ensemble"),
                ),
            ):
                status = pipeline.connect(str(weights), "Dedicated detector")
                annotated, count, elapsed_ms, model_name, device, labels = (
                    pipeline.detect_frame(frame)
                )

        load_model.assert_called_once_with(str(weights.resolve()))
        model.predict.assert_called_once()
        predict_args = model.predict.call_args.kwargs
        self.assertEqual(predict_args["conf"], 0.30)
        self.assertEqual(predict_args["imgsz"], 512)
        self.assertEqual(predict_args["device"], "cpu")
        self.assertEqual(predict_args["half"], False)
        self.assertIn("Dedicated detector", status)
        self.assertEqual((count, model_name, device), (1, "Dedicated detector", "CPU"))
        self.assertEqual(labels, (("Firearm", 1),))
        self.assertGreaterEqual(elapsed_ms, 0)
        self.assertTrue(app.np.any(annotated))
        self.assertFalse(app.np.any(frame))

    def test_realtime_event_log_is_bounded_and_escapes_event_text(self):
        events = type(app._REALTIME_EVENTS)(maxlen=2)
        with (
            patch.object(app, "_REALTIME_EVENTS", events),
            patch.object(app, "_REALTIME_ACTIVE_ALERT", None),
        ):
            app._record_realtime_event("info", "Earlier event")
            app._record_realtime_event("warning", "Candidate <script>bad</script>", alert=True)
            app._record_realtime_event("success", "Detector recovered")
            rendered_log = app._realtime_event_log_html()
            rendered_alert = app._realtime_alert_html()

        self.assertNotIn("Earlier event", rendered_log)
        self.assertIn("Detector recovered", rendered_log)
        self.assertNotIn("<script>", rendered_log)
        self.assertIn("&lt;script&gt;bad&lt;/script&gt;", rendered_alert)
        self.assertIn("aee-realtime-alert-warning", rendered_alert)

    def test_realtime_detection_events_are_deduplicated_until_detection_clears(self):
        events = type(app._REALTIME_EVENTS)(maxlen=50)
        with (
            patch.object(app, "_REALTIME_EVENTS", events),
            patch.object(app, "_REALTIME_ACTIVE_ALERT", None),
            patch.object(app, "_REALTIME_LAST_DETECTIONS", ()),
            patch.object(app, "_REALTIME_LAST_DETECTION_AT", 0.0),
            patch.object(app.time, "monotonic", side_effect=[10.0, 10.1, 16.0]),
            patch.object(app, "_queue_realtime_twilio_call"),
        ):
            app._record_realtime_detections((("Firearm", 1),))
            app._record_realtime_detections((("Firearm", 1),))
            app._record_realtime_detections(())
            app._record_realtime_detections((("Firearm", 1),))

        self.assertEqual(len(events), 2)

    def test_realtime_auto_call_is_queued_only_for_weapon_detections(self):
        events = type(app._REALTIME_EVENTS)(maxlen=50)
        with (
            patch.object(app, "_REALTIME_EVENTS", events),
            patch.object(app, "_REALTIME_ACTIVE_ALERT", None),
            patch.object(app, "_REALTIME_LAST_DETECTIONS", ()),
            patch.object(app, "_REALTIME_LAST_DETECTION_AT", 0.0),
            patch.object(
                app.time, "monotonic", side_effect=[10.0, 16.0, 22.0]
            ),
            patch.object(app, "_queue_realtime_twilio_call") as queue_call,
        ):
            app._record_realtime_event(
                "error", "Camera disconnected", alert=True
            )
            queue_call.assert_not_called()
            app._record_realtime_detections((("Person", 1),))
            app._record_realtime_detections((("Fire/Smoke", 1),))
            queue_call.assert_not_called()
            app._record_realtime_detections(
                (("Person", 1), ("Firearm", 1))
            )

        queue_call.assert_called_once_with()

    def test_realtime_call_number_requires_international_format_and_can_be_revoked(
        self,
    ):
        with tempfile.TemporaryDirectory() as temp_dir:
            settings_file = Path(temp_dir) / "realtime_call_settings.json"
            with (
                patch.object(app, "REALTIME_CALL_SETTINGS_FILE", settings_file),
                patch.dict(app.os.environ, {}, clear=True),
            ):
                invalid_status = app._save_realtime_call_settings(
                    "07900000000", True
                )
                self.assertIn("international number", invalid_status)
                self.assertFalse(settings_file.exists())

                saved_status = app._save_realtime_call_settings(
                    "+962 79 000 0000", True
                )
                saved = json.loads(settings_file.read_text(encoding="utf-8"))
                self.assertEqual(saved["phone_number"], "+962790000000")
                self.assertTrue(saved["approved"])
                self.assertIn("disabled until Twilio is configured", saved_status)

                app._save_realtime_call_settings("+962790000000", False)
                revoked = json.loads(settings_file.read_text(encoding="utf-8"))

        self.assertFalse(revoked["approved"])
        self.assertEqual(revoked["phone_number"], "+962790000000")

    def test_realtime_twilio_call_posts_approved_number_without_camera_details(self):
        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                return False

            def read(self):
                return json.dumps({"sid": "CA" + "a" * 32}).encode("utf-8")

        response = FakeResponse()
        with (
            patch.object(
                app.urllib.request, "urlopen", return_value=response
            ) as urlopen,
            patch.object(
                app, "_REALTIME_EVENTS", type(app._REALTIME_EVENTS)(maxlen=10)
            ),
            patch.object(app, "_REALTIME_ACTIVE_ALERT", None),
            patch.object(app, "_REALTIME_CALL_PENDING", False),
        ):
            app._place_realtime_twilio_call(
                "+962790000000",
                {
                    "account_sid": "AC" + "b" * 32,
                    "auth_token": "test-auth-token",
                    "from_number": "+15005550006",
                },
            )

        request = urlopen.call_args.args[0]
        request_body = urllib.parse.parse_qs(request.data.decode("utf-8"))
        self.assertEqual(request_body["To"], ["+962790000000"])
        self.assertEqual(request_body["From"], ["+15005550006"])
        self.assertIn("false alarm", request_body["Twiml"][0])
        self.assertNotIn("Firearm", request_body["Twiml"][0])
        self.assertTrue(request.get_header("Authorization").startswith("Basic "))

    def test_realtime_twilio_trial_restriction_retries_with_supported_template(self):
        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                return False

            def read(self):
                return json.dumps({"sid": "CA" + "a" * 32}).encode("utf-8")

        trial_error = app.urllib.error.HTTPError(
            "https://api.twilio.com/Calls.json",
            400,
            "Bad Request",
            {},
            io.BytesIO(json.dumps({
                "code": 0,
                "message": (
                    "Invalid or disallowed parameters provided - trial "
                    "accounts have limited parameter access."
                ),
            }).encode("utf-8")),
        )
        events = type(app._REALTIME_EVENTS)(maxlen=10)
        with (
            patch.object(
                app.urllib.request,
                "urlopen",
                side_effect=[trial_error, FakeResponse()],
            ) as urlopen,
            patch.object(app, "_REALTIME_EVENTS", events),
            patch.object(app, "_REALTIME_ACTIVE_ALERT", None),
            patch.object(app, "_REALTIME_CALL_PENDING", True),
        ):
            app._place_realtime_twilio_call(
                "+962790000000",
                {
                    "account_sid": "AC" + "b" * 32,
                    "auth_token": "test-auth-token",
                    "from_number": "+15005550006",
                },
            )

        self.assertEqual(urlopen.call_count, 2)
        initial_request = urlopen.call_args_list[0].args[0]
        initial_body = urllib.parse.parse_qs(
            initial_request.data.decode("utf-8")
        )
        self.assertEqual(initial_body["From"], ["+15005550006"])
        trial_request = urlopen.call_args_list[1].args[0]
        trial_body = urllib.parse.parse_qs(
            trial_request.data.decode("utf-8")
        )
        self.assertEqual(trial_body, {
            "To": ["+962790000000"],
            "Url": [app._REALTIME_TWILIO_TRIAL_TEMPLATE_URL],
        })
        self.assertIn(
            "trial text-to-speech template",
            events[-1]["message"],
        )
        self.assertIn("not the app's custom alert message", events[-1]["message"])

    def test_realtime_twilio_trial_template_rejection_is_reported(self):
        trial_error = app.urllib.error.HTTPError(
            "https://api.twilio.com/Calls.json",
            400,
            "Bad Request",
            {},
            io.BytesIO(json.dumps({
                "code": 0,
                "message": (
                    "Invalid or disallowed parameters provided - trial "
                    "accounts have limited parameter access."
                ),
            }).encode("utf-8")),
        )
        recipient_error = app.urllib.error.HTTPError(
            "https://api.twilio.com/Calls.json",
            400,
            "Bad Request",
            {},
            io.BytesIO(json.dumps({
                "code": 21219,
                "message": "Trial account cannot call unverified recipient.",
            }).encode("utf-8")),
        )
        events = type(app._REALTIME_EVENTS)(maxlen=10)
        with (
            patch.object(
                app.urllib.request,
                "urlopen",
                side_effect=[trial_error, recipient_error],
            ),
            patch.object(app, "_REALTIME_EVENTS", events),
            patch.object(app, "_REALTIME_ACTIVE_ALERT", None),
            patch.object(app, "_REALTIME_CALL_PENDING", True),
        ):
            app._place_realtime_twilio_call(
                "+962790000000",
                {
                    "account_sid": "AC" + "b" * 32,
                    "auth_token": "test-auth-token",
                    "from_number": "+15005550006",
                },
            )

        self.assertEqual(events[-1]["severity"], "error")
        self.assertIn("Twilio error 21219", events[-1]["message"])
        self.assertIn(
            "recipient numbers verified in Twilio",
            events[-1]["message"],
        )

    def test_realtime_twilio_rejections_include_safe_actionable_details(self):
        test_cases = (
            (
                21211,
                "Check the approved recipient number and country code",
            ),
            (
                21212,
                "use a voice-enabled Twilio number",
            ),
            (
                21219,
                "recipient numbers verified in Twilio",
            ),
            (
                99999,
                "Twilio response: Rejected destination [phone number]",
                "Twilio error 99999",
            ),
            (
                0,
                "Twilio response: Rejected destination [phone number]",
                "no usable error code",
            ),
        )
        account_sid = "AC" + "b" * 32
        auth_token = "test-auth-token"
        for code, expected_hint, expected_code_detail in test_cases:
            with self.subTest(twilio_error_code=code):
                body = json.dumps({
                    "code": code,
                    "message": (
                        "Rejected destination +15551234567 from "
                        "+15005550006 for " + account_sid
                        + " token " + auth_token
                    ),
                }).encode("utf-8")
                error = app.urllib.error.HTTPError(
                    "https://api.twilio.com/Calls.json",
                    400,
                    "Bad Request",
                    {},
                    io.BytesIO(body),
                )
                events = type(app._REALTIME_EVENTS)(maxlen=10)
                with (
                    patch.object(
                        app.urllib.request, "urlopen", side_effect=error
                    ),
                    patch.object(app, "_REALTIME_EVENTS", events),
                    patch.object(app, "_REALTIME_ACTIVE_ALERT", None),
                    patch.object(app, "_REALTIME_CALL_PENDING", True),
                ):
                    app._place_realtime_twilio_call(
                        "+962790000000",
                        {
                            "account_sid": account_sid,
                            "auth_token": auth_token,
                            "from_number": "+15005550006",
                        },
                    )

                message = events[-1]["message"]
                self.assertIn(expected_code_detail, message)
                self.assertIn(expected_hint, message)
                self.assertNotIn("+15551234567", message)
                self.assertNotIn("+15005550006", message)
                self.assertNotIn(account_sid, message)
                self.assertNotIn(auth_token, message)
                if code in {0, 99999}:
                    self.assertIn("Monitor > Debugger", message)

    def test_realtime_frame_errors_are_deduplicated_and_recovery_updates_alert(self):
        frame = app.np.zeros((8, 8, 3), dtype=app.np.uint8)
        events = type(app._REALTIME_EVENTS)(maxlen=50)
        with (
            patch.object(app, "_REALTIME_EVENTS", events),
            patch.object(app, "_REALTIME_ACTIVE_ALERT", None),
            patch.object(app, "_REALTIME_LAST_ERROR", None),
            patch.object(app, "_REALTIME_LAST_DETECTIONS", ()),
            patch.object(
                app._REALTIME_PIPELINE,
                "detect_frame",
                side_effect=[
                    RuntimeError("camera/model unavailable"),
                    RuntimeError("camera/model unavailable"),
                    (frame, 0, 9.0, "Test model", "CPU", ()),
                ],
            ),
        ):
            app._realtime_detect_frame(frame)
            app._realtime_detect_frame(frame)
            app._realtime_detect_frame(frame)
            log_html = app._realtime_event_log_html()
            alert_html = app._realtime_alert_html()

        self.assertEqual(log_html.count("camera/model unavailable"), 1)
        self.assertIn("Live detection recovered.", log_html)
        self.assertIn("Pipeline recovered", alert_html)

    def test_realtime_pipeline_requires_a_configured_model_before_inference(self):
        pipeline = app.RealtimeDetectionPipeline()
        with self.assertRaisesRegex(RuntimeError, "Connect one detector model"):
            pipeline.detect_frame(app.np.zeros((8, 8, 3), dtype=app.np.uint8))

    def test_realtime_model_choices_report_missing_local_weights(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_dir = Path(temp_dir) / "models"
            model_dir.mkdir()
            present = model_dir / "present.pt"
            present.write_bytes(b"weights")
            manifest = model_dir / "ensemble_manifest.json"
            manifest.write_text(json.dumps([
                {"name": "Present detector", "path": str(present)},
                {"name": "Missing detector", "path": "missing.pt"},
            ]), encoding="utf-8")
            with (
                patch.object(app, "MODEL_DIR", model_dir),
                patch.object(app, "MANIFEST", manifest),
            ):
                choices, status = app._realtime_model_choices()

        self.assertEqual(len(choices), 2)
        self.assertIn("Present detector · ready", choices[0][0])
        self.assertIn("Missing detector · weights missing", choices[1][0])
        self.assertIn("one configured model", status)

    def test_realtime_detection_page_has_own_camera_stream_and_navigation(self):
        source = Path(app.__file__).read_text(encoding="utf-8")
        navigation = app._side_navigation_html()
        self.assertNotIn('with gr.Tab("Real-time Detection"', source)
        self.assertIn('elem_id="aee-realtime-page"', source)
        self.assertIn('with gr.Tab("Overview")', source)
        self.assertIn("aee-realtime-page-active", app._JS_HEAD)
        self.assertIn(
            "body.aee-realtime-page-active .gradio-container .contain "
            "#aee-realtime-page",
            app.CSS,
        )
        self.assertIn("body.aee-realtime-page-active #aee-analysis-workspace", app.CSS)
        self.assertIn('sources=["webcam"]', source)
        self.assertIn("realtime_camera.stream(", source)
        self.assertIn("stream_every=0.1", source)
        self.assertIn("concurrency_limit=1", source)
        self.assertIn("data-aee-nav-tab=\"Real-time Detection\"", navigation)
        self.assertIn("uploaded-video analysis", source)
        self.assertIn("Local processing", source)
        self.assertIn("Camera frames are not saved", source)
        self.assertIn("Only weapon detections", source)
        self.assertIn('elem_classes="aee-realtime-setup"', source)
        self.assertIn('elem_classes="aee-realtime-feed"', source)
        self.assertIn('elem_classes="aee-realtime-call-row"', source)
        self.assertIn('elem_classes="aee-realtime-call-controls"', source)
        self.assertIn('class="aee-realtime-hero-mark"', source)
        self.assertIn(".aee-realtime-hero", app.CSS)
        self.assertIn(".aee-realtime-page button:focus-visible", app.CSS)
        self.assertIn(
            '.aee-realtime-page input:not([type="checkbox"])::placeholder',
            app.CSS,
        )
        self.assertIn('elem_classes="aee-realtime-model"', source)
        self.assertIn('.aee-realtime-model [role="option"]', app.CSS)
        self.assertIn("animation:aee-realtime-page-in .2s ease-out;", app.CSS)
        self.assertNotIn(
            "animation:aee-realtime-page-in .2s ease-out both;",
            app.CSS,
        )
        self.assertIn(
            '.aee-realtime-page .aee-realtime-model [role="combobox"]:focus-visible',
            app.CSS,
        )
        self.assertIn("var(--block-background-fill", app.CSS)
        self.assertIn("var(--body-text-color", app.CSS)
        self.assertIn('html[data-theme="light"] .aee-realtime-page button:not(.primary)', app.CSS)
        self.assertIn(".aee-realtime-call-settings", app.CSS)
        self.assertIn("@media(max-width:900px)", app.CSS)
        self.assertIn("@media(max-width:600px)", app.CSS)
        self.assertIn("realtime_monitor.tick(", source)
        self.assertIn('elem_id="aee-realtime-call-number"', source)
        self.assertIn("realtime_call_save.click(", source)
        self.assertIn("realtime_clear_log.click(", source)
        self.assertIn("realtime_dismiss_alert.click(", source)

    def test_realtime_model_dropdown_uses_supported_gradio_arguments(self):
        source = Path(app.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        model_dropdown = next(
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "realtime_model"
                for target in node.targets
            )
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and node.value.func.attr == "Dropdown"
        )
        supported_arguments = inspect.signature(
            app.gr.Dropdown.__init__
        ).parameters
        unsupported_arguments = [
            keyword.arg
            for keyword in model_dropdown.keywords
            if keyword.arg is not None and keyword.arg not in supported_arguments
        ]

        self.assertEqual(unsupported_arguments, [])

    def test_realtime_alerts_use_the_notification_tone_once_per_alert(self):
        events = type(app._REALTIME_EVENTS)(maxlen=2)
        with (
            patch.object(app, "_REALTIME_EVENTS", events),
            patch.object(app, "_REALTIME_ACTIVE_ALERT", None),
        ):
            app._record_realtime_event("error", "Camera disconnected", alert=True)
            alert = app._realtime_alert_html()

        self.assertRegex(alert, r'data-aee-realtime-alert-id="\d+"')
        sound_sync = app._JS_HEAD.split(
            "function syncAeeRealtimeAlertSound(){", 1
        )[1].split("\n  document.addEventListener('pointerdown'", 1)[0]
        self.assertIn("alertId === aeeLastRealtimeAlertSoundId", sound_sync)
        self.assertIn("playAeeNotificationSound();", sound_sync)
        self.assertIn("syncAeeRealtimeAlertSound();", app._JS_HEAD)

    def test_feedback_controls_have_modern_theme_and_focus_styles(self):
        for css in (
            "#aee-feedback-kind .wrap,#aee-feedback-kind .input-container,",
            "#aee-feedback-kind .options",
            "#aee-feedback-attach button:hover:not(:disabled)",
            "button#aee-feedback-attach:hover:not(:disabled)",
            "#aee-feedback-send button:focus-visible",
            "button#aee-feedback-send:focus-visible",
            "display:inline-flex!important;align-items:center!important;justify-content:center!important;",
            "button#aee-feedback-send:disabled",
            "html[data-theme=\"light\"] button#aee-feedback-send",
            "background:linear-gradient(120deg,#4b8cff,#3567f6 55%,#5b50e8)",
            "input#aee-feedback-file-name",
        ):
            with self.subTest(css=css):
                self.assertIn(css, app.CSS)
        self.assertIn(
            "setImportantStyle('top', `${Math.round(rect.bottom + gap)}px`);",
            app._JS_HEAD,
        )
        self.assertIn("setImportantStyle('bottom', 'auto');", app._JS_HEAD)
        self.assertIn("window.addEventListener('scroll', scheduleFeedbackDropdownPosition, true);",
                      app._JS_HEAD)

    def test_feedback_is_emailed_and_retained_locally(self):
        session = {
            "user_id": "user-123",
            "email": "person@example.com",
            "display_name": "Person",
            "refresh_token": "refresh-token",
        }
        image_bytes = b"\x89PNG\r\n\x1a\nscreenshot"
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "screen.png"
            image_path.write_bytes(image_bytes)
            feedback_root = Path(temp_dir) / "feedback"
            with (
                patch.object(app, "APP_DATA", Path(temp_dir)),
                patch.dict(app._FEEDBACK_LAST_SENT, {}, clear=True),
                patch.object(
                    app._account_client, "submit_feedback",
                    return_value=session,
                ) as submit,
            ):
                result = app._submit_feedback_ui(
                    "Bug report", "The export button does not respond.",
                    str(image_path), session,
                )

        submit.assert_called_once_with(
            session, "Bug report", "The export button does not respond.",
            "screen.png", image_bytes,
        )
        self.assertIn("emailed to the project team", result[0])
        self.assertEqual(len(result), 6)
        self.assertEqual(result[1], "")
        self.assertIsNone(result[2])
        self.assertEqual(result[5], session)
        record = json.loads(
            (feedback_root / "feedback.jsonl").read_text(encoding="utf-8")
        )
        self.assertEqual(record["email"], "person@example.com")
        self.assertEqual(
            (feedback_root / record["attachment"]).read_bytes(), image_bytes,
        )

    def test_feedback_email_failure_is_explicit_and_saved_locally(self):
        session = {
            "user_id": "user-456",
            "email": "person@example.com",
            "refresh_token": "refresh-token",
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            feedback_root = Path(temp_dir) / "feedback"
            with (
                patch.object(app, "APP_DATA", Path(temp_dir)),
                patch.dict(app._FEEDBACK_LAST_SENT, {}, clear=True),
                patch.object(
                    app._account_client, "submit_feedback",
                    side_effect=account_client.AccountError(
                        "The feedback email could not be delivered."
                    ),
                ),
            ):
                result = app._submit_feedback_ui(
                    "Question", "How do I export an analysis?", None, session,
                )

        self.assertIn("email delivery failed", result[0].lower())
        self.assertIn("saved on this computer", result[0].lower())
        self.assertEqual(len(result), 6)
        self.assertEqual(result[1], {"__type__": "update"})
        record = json.loads(
            (feedback_root / "feedback.jsonl").read_text(encoding="utf-8")
        )
        self.assertEqual(record["message"], "How do I export an analysis?")

    def test_analysis_notification_is_rendered_in_app_with_bell_icon(self):
        notification = app._analysis_notification_html()

        self.assertIn('class="aee-notification-center"', notification)
        self.assertIn('role="status"', notification)
        self.assertIn('aria-live="polite"', notification)
        self.assertIn('data-aee-notification-toggle', notification)
        self.assertIn('aria-expanded="false"', notification)
        self.assertIn('class="aee-notification-popover"', notification)
        self.assertNotIn('hidden>', notification)
        self.assertIn("<svg", notification)
        self.assertIn('data-aee-notification-list', notification)
        self.assertIn('data-aee-notification-read-all', notification)
        self.assertIn('data-aee-notification-clear', notification)
        self.assertIn('data-aee-notification-sound', notification)
        self.assertIn("display:none", app.CSS)
        self.assertIn(".aee-notification-center.is-open .aee-notification-popover", app.CSS)

    def test_analysis_notification_escapes_dynamic_message(self):
        notification = app._analysis_notification_state_html("<script>alert(1)</script>")

        self.assertIn(
            'data-aee-notification-message="&lt;script&gt;alert(1)&lt;/script&gt;"',
            notification,
        )
        self.assertNotIn("<script>", notification)

    def test_completed_analysis_updates_the_in_app_notification(self):
        status, notification_state = app._analysis_notification_update(
            "History warning" + app._ANALYSIS_COMPLETE_MARKER
        )

        self.assertEqual(status, "History warning")
        self.assertIn('data-aee-notification-id=', notification_state)
        self.assertIn(
            "Analysis complete. You can review the result now.",
            notification_state,
        )

    def test_analysis_without_completion_marker_keeps_notification_idle(self):
        status, notification_state = app._analysis_notification_update("")

        self.assertEqual(status, "")
        self.assertEqual(notification_state, "")

    def test_notification_bell_matches_theme_toggle_size_and_is_adjacent(self):
        hero = app._hero_html({"n_models": 0})

        self.assertIn(
            ".aee-toolbar .aee-notification-button{width:42px!important;height:42px!important;",
            app.CSS,
        )
        self.assertIn("min-height:42px!important", app.CSS)
        self.assertIn(
            ".aee-toolbar .aee-notification-button{width:36px!important;height:36px!important;",
            app.CSS,
        )
        self.assertIn(
            'id="theme-toggle"',
            hero,
        )
        self.assertEqual(hero.count('class="aee-notification-center"'), 1)
        self.assertLess(hero.index('id="theme-toggle"'),
                        hero.index('class="aee-notification-center"'))
        self.assertIn("syncAeeNotificationState();", app._JS_HEAD)
        self.assertIn("center.classList.toggle('is-open', !open)", app._JS_HEAD)
        self.assertIn("state.dataset.aeeNotificationSynced === eventId", app._JS_HEAD)

    def test_notification_center_persists_history_and_supports_sound_and_read_actions(self):
        self.assertIn("aee-notifications-v1", app._JS_HEAD)
        self.assertIn("AEE_NOTIFICATION_LIMIT = 50", app._JS_HEAD)
        self.assertIn("data-aee-notification-mark-read", app._JS_HEAD)
        self.assertIn("data-aee-notification-read-all", app._JS_HEAD)
        self.assertIn("data-aee-notification-clear", app._JS_HEAD)
        self.assertIn("aee-notification-sound-v1", app._JS_HEAD)
        self.assertIn("playAeeNotificationSound()", app._JS_HEAD)
        self.assertIn("toast(message, 'success', 5000)", app._JS_HEAD)

    def test_language_updates_do_not_rebuild_notification_list_in_mutation_loop(self):
        language_handler = app._JS_HEAD.split(
            "function applyAeeLanguage(language, persist){", 1
        )[1].split("\n  function initializeAeeLanguageSelector(){", 1)[0]

        self.assertIn("aeeTranslateSubtree(document.documentElement, arabic);",
                      language_handler)
        self.assertNotIn("updateAeeNotificationCenter();", language_handler)
        self.assertIn(
            "new MutationObserver(liftAeeNavigation).observe(document.documentElement,",
            app._JS_HEAD,
        )

    def test_resource_monitor_displays_cpu_memory_and_nvidia_gpu_usage(self):
        memory = SimpleNamespace(
            total=16 * 1024 ** 3, available=8 * 1024 ** 3, percent=50.0,
        )
        nvidia_result = SimpleNamespace(
            stdout="NVIDIA GeForce GTX 1050 Ti, 23, 2048, 4096\n",
        )
        with (
            patch.object(app.psutil, "cpu_percent", return_value=37.5),
            patch.object(app.psutil, "virtual_memory", return_value=memory),
            patch.object(
                app.psutil, "Process",
                return_value=SimpleNamespace(
                    memory_info=lambda: SimpleNamespace(rss=512 * 1024 ** 2)
                ),
            ),
            patch.object(app.shutil, "which", return_value="nvidia-smi"),
            patch.object(app.subprocess, "run", return_value=nvidia_result),
            patch.object(
                app.Ensemble, "get",
                return_value=SimpleNamespace(device_name="NVIDIA GeForce GTX 1050 Ti"),
            ),
        ):
            panel = app._resource_usage_html()

        self.assertIn("Live system usage", panel)
        self.assertIn("System CPU", panel)
        self.assertIn("System RAM", panel)
        self.assertIn("NVIDIA GeForce GTX 1050 Ti", panel)
        self.assertIn("2,048 / 4,096 MiB", panel)
        self.assertIn("App RAM: 512 MiB", panel)

    def test_resource_monitor_explains_when_nvidia_telemetry_is_unavailable(self):
        memory = SimpleNamespace(total=8 * 1024 ** 3, available=4 * 1024 ** 3, percent=50)
        with (
            patch.object(app.psutil, "cpu_percent", return_value=12),
            patch.object(app.psutil, "virtual_memory", return_value=memory),
            patch.object(
                app.psutil, "Process",
                return_value=SimpleNamespace(
                    memory_info=lambda: SimpleNamespace(rss=128 * 1024 ** 2)
                ),
            ),
            patch.object(app.shutil, "which", return_value=None),
            patch.object(
                app.Ensemble, "get",
                return_value=SimpleNamespace(device_name="CPU"),
            ),
        ):
            panel = app._resource_usage_html()

        self.assertIn("NVIDIA GPU telemetry unavailable", panel)
        self.assertIn("Install or enable NVIDIA drivers", panel)

    def test_resource_monitor_uses_windows_fallback_without_psutil(self):
        stats = {
            "cpu_percent": 42.0,
            "memory_percent": 50.0,
            "memory_total": 16 * 1024 ** 3,
            "memory_available": 8 * 1024 ** 3,
            "process_rss": 512 * 1024 ** 2,
        }
        with (
            patch.object(app, "psutil", None),
            patch.object(app, "_windows_resource_stats", return_value=stats),
            patch.object(app.shutil, "which", return_value=None),
            patch.object(
                app.Ensemble, "get",
                return_value=SimpleNamespace(device_name="CPU"),
            ),
        ):
            panel = app._resource_usage_html()

        self.assertIn("42%", panel)
        self.assertIn("8.0 / 16.0 GiB total", panel)
        self.assertIn("App RAM: 512 MiB", panel)

    def test_light_theme_uses_requested_palette_and_styles_gradio_controls(self):
        light_theme = app.CSS.split('html[data-theme="light"]{', 1)[1].split(
            "\n}", 1
        )[0]
        for color in (
            "#FFF0CC",
            "#796253",
            "#A58D91",
            "#DDA16C",
            "#F28C32",
            "#B58C99",
        ):
            with self.subTest(color=color):
                self.assertIn(color, light_theme)

        self.assertIn("--body-background-fill:#FFF0CC", light_theme)
        self.assertIn("--button-primary-background-fill:#F28C32", light_theme)
        self.assertIn("--card-top:#796253", light_theme)
        self.assertIn("--card-glass:#A58D91", light_theme)
        self.assertIn("--card-transition:#DDA16C", light_theme)
        self.assertIn("--card-glow:#F28C32", light_theme)
        self.assertIn("--card-lavender:#B58C99", light_theme)
        self.assertIn("html[data-theme=\"light\"] .gradio-container input", app.CSS)
        self.assertIn("html[data-theme=\"light\"] .aee-utility-window-shell", app.CSS)
        self.assertIn("html[data-theme=\"light\"] .aee-project-feature", app.CSS)
        self.assertIn("html[data-theme=\"light\"] .aee-upload-shell", app.CSS)
        self.assertIn("html[data-theme=\"light\"] .aee-account-auth-form input", app.CSS)
        self.assertIn("html[data-theme=\"light\"] .aee-account-auth-form button.aee-account-submit", app.CSS)
        self.assertIn("html[data-theme=\"light\"] .aee-workflow-step", app.CSS)
        self.assertIn("html[data-theme=\"light\"] .aee-card .aee-model", app.CSS)
        self.assertIn("html[data-theme=\"light\"] body .gradio-container .contain .table-container th", app.CSS)
        self.assertIn("html[data-theme=\"light\"] body .gradio-container .contain button.aee-btn-run", app.CSS)
        self.assertIn("html[data-theme=\"light\"] body .gradio-container .contain .aee-nav-drawer", app.CSS)
        self.assertIn("--body-background-fill:#FFF0CC!important", app.CSS)
        self.assertIn("@media(max-width:720px)", app.CSS)
        self.assertIn(".gradio-container .main.fillable>.wrap", app._JS_HEAD)
        self.assertIn("@media(max-width:380px)", app._JS_HEAD)
        self.assertIn(".aee-nav-open .aee-nav-toggle{display:none!important;}", app._JS_HEAD)
        self.assertIn(".aee-nav-logo{flex:0 0 42px;}", app._JS_HEAD)
        self.assertIn(".aee-tabs [role=\"tablist\"]", app.CSS)

    def test_home_analysis_uses_detailed_progress_without_default_loading_overlay(self):
        source = (Path(__file__).resolve().parents[1] / "app.py").read_text(
            encoding="utf-8"
        )
        analysis_events = source.split(
            "process_event = process_btn.click(", 1
        )[1].split("account_auth_mode_btn.click(", 1)[0]

        self.assertEqual(analysis_events.count('show_progress="hidden"'), 5)
        self.assertNotIn('show_progress="full"', analysis_events)

    def test_weapon_models_use_consistent_050_confidence_gates(self):
        for name in (
            "firearm_yolov8n", "weapon_yolo26x", "cypher_weapon",
            "weapon_detection", "weapon_yolov8",
        ):
            for label in app.WEAPONS:
                with self.subTest(model=name, label=label):
                    self.assertEqual(app._resolve_conf_gate(name, label), 0.50)

    def test_firearm_model_predicts_below_manifest_confidence_to_apply_app_gate(self):
        class FakeBox:
            def __init__(self, confidence):
                self.cls = [0]
                self.conf = [confidence]
                self.xyxy = [app.np.array([2.0, 3.0, 22.0, 23.0])]

        model = SimpleNamespace(
            names={0: "Firearm"},
            predict=Mock(return_value=[
                SimpleNamespace(boxes=[FakeBox(0.45), FakeBox(0.55)]),
            ]),
        )
        ensemble = app.Ensemble.__new__(app.Ensemble)
        ensemble.models = [{
            "name": "firearm_yolov8n", "enabled": True, "conf": 0.15,
            "base_conf": 0.75, "yolo": model, "names": model.names,
            "candidate_count": 0, "last_error": None, "error_count": 0,
            "infer_ms": 0.0, "weapon_pre_gate_count": 0,
            "weapon_gate_rejected_count": 0, "weapon_candidate_count": 0,
            "max_weapon_confidence": 0.0,
        }]
        ensemble.device = "cpu"
        ensemble.half = False

        detections = ensemble.detect(
            app.np.zeros((32, 32, 3), dtype=app.np.uint8),
        )

        self.assertEqual(model.predict.call_args.kwargs["conf"], 0.15)
        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0]["confidence"], 0.55)
        self.assertEqual(ensemble.models[0]["weapon_pre_gate_count"], 2)
        self.assertEqual(ensemble.models[0]["weapon_gate_rejected_count"], 1)
        self.assertEqual(ensemble.models[0]["weapon_candidate_count"], 1)
        self.assertEqual(ensemble.models[0]["max_weapon_confidence"], 0.55)

    def test_ensemble_loads_relative_manifest_models_from_model_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            model_dir = Path(temp) / "models"
            model_dir.mkdir()
            model_names = [
                "firearm_yolov8n",
                "weapon_yolo26x",
                "cypher_weapon",
                "weapon_detection",
                "weapon_yolov8",
                "person_face",
            ]
            manifest = model_dir / "ensemble_manifest.json"
            manifest.write_text(json.dumps([
                {"path": f"{name}.pt", "name": name,
                 "conf": 0.75 if name == "firearm_yolov8n" else 0.15}
                for name in model_names
            ]), encoding="utf-8")
            for name in model_names:
                (model_dir / f"{name}.pt").write_bytes(b"model")

            loaded_paths = []

            def load_model(path):
                loaded_paths.append(Path(path))
                return SimpleNamespace(names={0: "object"})

            with (
                patch.object(app, "MODEL_DIR", model_dir),
                patch.object(app, "MANIFEST", manifest),
                patch.object(app, "_resolve_inference_device", return_value=("cpu", False)),
                patch.object(app, "YOLO", side_effect=load_model),
            ):
                ensemble = app.Ensemble()

        self.assertEqual(
            loaded_paths,
            [model_dir / f"{name}.pt" for name in model_names],
        )
        self.assertEqual(
            [model["name"] for model in ensemble.models],
            model_names,
        )
        self.assertEqual(ensemble.models[0]["base_conf"], 0.75)
        self.assertEqual(ensemble.models[0]["conf"], 0.15)

    def test_ensemble_merge_preserves_each_contributing_model(self):
        detections = [
            {"label": "Firearm", "confidence": 0.91,
             "bbox": (10, 10, 50, 50), "source": "cypher_weapon",
             "sources": ["cypher_weapon"],
             "source_confidences": {"cypher_weapon": 0.91}},
            {"label": "Firearm", "confidence": 0.82,
             "bbox": (11, 11, 51, 51), "source": "weapon_yolo26x",
             "sources": ["weapon_yolo26x"],
             "source_confidences": {"weapon_yolo26x": 0.82}},
        ]

        with patch.object(app.FUSION, "prob", return_value=1.0):
            merged = app.merge_and_filter(detections)

        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["source"], "cypher_weapon")
        self.assertEqual(
            merged[0]["sources"],
            ["cypher_weapon", "weapon_yolo26x"],
        )
        self.assertEqual(
            merged[0]["source_confidences"],
            {"cypher_weapon": 0.91, "weapon_yolo26x": 0.82},
        )
        selected_model = {"name": "cypher_weapon", "enabled": True}
        ensemble = SimpleNamespace(models=[
            {"name": "weapon_yolo26x", "enabled": True}, selected_model,
        ])
        self.assertIs(app._model_for_detection(ensemble, merged[0]), selected_model)

    def test_comparative_heatmap_keeps_each_models_own_confidence(self):
        label = next(iter(app.WEAPONS))
        result = SimpleNamespace(
            video_name="sample.mp4",
            detections=[{
                "kind": "object", "label": label, "timestamp": 1.0,
                "confidence": 0.91, "source": "cypher_weapon",
                "sources": ["cypher_weapon", "weapon_yolo26x"],
                "source_confidences": {
                    "cypher_weapon": 0.91, "weapon_yolo26x": 0.82,
                },
            }],
        )
        master_map = [{
            "video": "sample.mp4", "src_start": 0.0, "src_end": 10.0,
            "master_start": 0.0, "master_end": 10.0,
        }]

        with patch.object(app, "_MASTER_MAP", master_map):
            payload = app._compute_heatmap_payload([result])

        self.assertEqual(
            payload["models"]["cypher_weapon"]["mean_confidence"], 0.91,
        )
        self.assertEqual(
            payload["models"]["weapon_yolo26x"]["mean_confidence"], 0.82,
        )

    def test_ensemble_logs_model_failures_and_keeps_other_models_running(self):
        class FakeBox:
            cls = [0]
            conf = [0.90]
            xyxy = [app.np.array([2.0, 3.0, 22.0, 23.0])]

        class MalformedBox:
            cls = [0]
            conf = [0.90]

        failed = {
            "name": "broken_model", "enabled": True, "conf": 0.15,
            "yolo": SimpleNamespace(
                predict=Mock(side_effect=RuntimeError("predict failed")),
            ),
            "candidate_count": 0, "error_count": 0, "last_error": None,
            "infer_ms": 0.0,
        }
        malformed = {
            "name": "malformed_model", "enabled": True, "conf": 0.15,
            "yolo": SimpleNamespace(
                predict=Mock(return_value=[
                    SimpleNamespace(boxes=[MalformedBox()]),
                ]),
            ),
            "names": {0: "Firearm"},
            "candidate_count": 0, "error_count": 0, "last_error": None,
            "infer_ms": 0.0,
        }
        working = {
            "name": "working_model", "enabled": True, "conf": 0.15,
            "yolo": SimpleNamespace(
                predict=Mock(return_value=[
                    SimpleNamespace(boxes=[FakeBox()]),
                ]),
            ),
            "names": {0: "Firearm"},
            "candidate_count": 0, "error_count": 0, "last_error": None,
            "infer_ms": 0.0,
        }
        ensemble = app.Ensemble.__new__(app.Ensemble)
        ensemble.models = [failed, malformed, working]
        ensemble.device = "cpu"
        ensemble.half = False
        frame = app.np.zeros((32, 32, 3), dtype=app.np.uint8)

        with self.assertLogs(app.log, level="WARNING") as captured:
            first = ensemble.detect(frame)
            second = ensemble.detect(frame)

        warnings = [
            message for message in captured.output
            if "Inference failed for model" in message
        ]
        self.assertEqual(len(warnings), 2)
        self.assertTrue(any("broken_model" in message for message in warnings))
        self.assertTrue(any("malformed_model" in message for message in warnings))
        self.assertEqual(failed["error_count"], 2)
        self.assertEqual(failed["last_error"], "RuntimeError: predict failed")
        self.assertEqual(malformed["error_count"], 2)
        self.assertEqual(working["candidate_count"], 2)
        self.assertEqual([d["source"] for d in first], ["working_model"])
        self.assertEqual([d["source"] for d in second], ["working_model"])

    def test_analysis_progress_exposes_per_model_errors_and_candidate_counts(self):
        progress = app._progress_html(
            "detect", 0.5, "Running models", 1.0, "sample.mp4", 1, 1, 0.5,
            model_times={
                "broken_model": {
                    "infer_ms": 0.0, "candidate_count": 0,
                    "last_error": "RuntimeError: prediction failed",
                    "error_count": 2, "enabled": True,
                },
                "working_model": {
                    "infer_ms": 12.0, "candidate_count": 3,
                    "last_error": None, "error_count": 0, "enabled": True,
                    "predict_conf": 0.15, "weapon_conf_gate": 0.50,
                    "weapon_pre_gate_count": 2,
                    "weapon_gate_rejected_count": 1,
                    "weapon_candidate_count": 1,
                    "max_weapon_confidence": 0.55,
                },
            },
        )

        self.assertIn("weapon confidence gate diagnostics", progress)
        self.assertIn("3 detections · 12 ms", progress)
        self.assertIn(
            "Weapon boxes ≥0.15: 2 before app gate · 1 rejected · "
            "1 passed · peak 0.55 (gate 0.50)",
            progress,
        )
        self.assertIn("error · 2 failures", progress)
        self.assertIn("RuntimeError: prediction failed", progress)

    def test_gradio_loading_overlays_use_accessible_motion_aware_styles(self):
        self.assertIn(".gradio-container .wrap.generating", app.CSS)
        self.assertIn(".wrap.generating .progress-bar-wrap", app.CSS)
        self.assertIn("@media(prefers-reduced-motion:reduce)", app.CSS)
        self.assertIn(".wrap.generating::before{animation:none;}", app.CSS)

    def test_required_sign_in_screen_scrolls_on_short_viewports(self):
        self.assertIn(
            "body.aee-access-required #aee-account-window .column.wrap{display:flex!important;",
            app.CSS,
        )
        self.assertIn("align-items:stretch!important;justify-content:flex-start!important;", app.CSS)
        self.assertIn("overflow-x:hidden!important;overflow-y:auto!important;", app.CSS)
        self.assertIn("-webkit-overflow-scrolling:touch;scrollbar-gutter:stable;", app.CSS)
        self.assertIn("flex:0 0 auto!important;margin:0 auto 24px!important;", app.CSS)
        self.assertIn("padding:14px 14px max(22px,env(safe-area-inset-bottom))!important;", app.CSS)

    def test_google_sign_in_is_first_option_on_required_sign_in_screen(self):
        source = Path(app.__file__).read_text(encoding="utf-8")
        auth_form = source.split(
            'elem_classes=["aee-account-auth-form"],', 1
        )[1].split("with gr.Accordion(", 1)[0]

        self.assertLess(
            auth_form.index("account_google_btn = gr.Button"),
            auth_form.index("account_display_name_input = gr.Textbox"),
        )
        self.assertIn('visible=True', auth_form)
        self.assertIn("or continue with email", auth_form)

    def test_updates_badge_uses_installed_version_over_stale_updater_version(self):
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp) / "version.txt").write_text("1.2.56", encoding="utf-8")
            with (
                patch.dict("os.environ", {"AEE_APP_DIR": temp}),
                patch.object(
                    app._update_client, "current_version", return_value="1.2.45"
                ),
            ):
                badge = app._updates_intro_html()

        self.assertIn("Installed version&nbsp; v1.2.56", badge)
        self.assertNotIn("Installed version&nbsp; v1.2.45", badge)

    def test_video_prefetch_keeps_frame_order_and_decode_timestamps(self):
        class Capture:
            def __init__(self):
                self.frames = [("first", 40.0), ("second", 80.0)]
                self.last_position = 0.0
                self.released = False

            def read(self):
                if self.frames:
                    frame, self.last_position = self.frames.pop(0)
                    return True, frame
                return False, None

            def get(self, _property):
                return self.last_position

            def release(self):
                self.released = True

        capture = Capture()
        frames = list(app.Processor._prefetch_frames(capture, queue_size=2))

        self.assertEqual(
            [(index, frame, timestamp) for index, ok, frame, timestamp in frames if ok],
            [(0, "first", 40.0), (1, "second", 80.0)],
        )
        self.assertTrue(capture.released)
        self.assertEqual([index for index, _, _, _ in frames], list(range(len(frames))))

    def test_analysis_outputs_panel_previews_video_analysis_deliverables(self):
        panel = app._analysis_outputs_panel_html()

        self.assertIn("What your analysis delivers", panel)
        self.assertIn("Timestamped detections", panel)
        self.assertIn("Threat and context insights", panel)
        self.assertIn("Object tracking", panel)
        self.assertIn("Visual explanations", panel)
        self.assertIn("Evidence-ready exports", panel)
        self.assertIn("Review-ready media", panel)
        self.assertIn("automated detections are leads", panel)
        self.assertNotIn("Ensemble Configuration", panel)

    def test_update_progress_bar_supports_unknown_download_size(self):
        progress = app._update_progress_html(
            0, "Downloading update package (size unknown)", indeterminate=True
        )

        self.assertIn("aee-update-progress-indeterminate", progress)
        self.assertIn('aria-valuenow="0"', progress)
        self.assertIn("Downloading update package (size unknown)", progress)

    def test_update_download_and_install_keep_completed_progress_visible(self):
        staged = {"app_id": app._update_client.APP_ID, "version": "1.2.51"}
        download_steps = [
            (0.5, "Downloading update package", None, None, False),
            (1, "Update downloaded", staged, None, True),
        ]
        with patch.object(app, "_run_update_task", return_value=iter(download_steps)):
            download_result = list(app._download_update_ui({"available": True}))
        self.assertIn("Download complete and verified", download_result[-1][0])
        self.assertIn('aria-valuenow="100"', download_result[-1][0])

        install_steps = [
            (0.5, "Installing update: app.py", None, None, False),
            (1, "Update installed", None, None, True),
        ]
        with patch.object(app, "_run_update_task", return_value=iter(install_steps)):
            install_result = list(app._apply_update_ui(staged))
        self.assertIn("Installation complete", install_result[-1][0])
        self.assertIn('aria-valuenow="100"', install_result[-1][0])

    def test_guest_startup_restores_profile_and_settings_state(self):
        profile = {"display_name": "Local Guest", "avatar_url": ""}
        with (
            patch.object(app._account_client, "load_session", return_value=None),
            patch.object(app._account_client, "guest_mode_selected", return_value=True),
            patch.object(app._account_client, "load_guest_profile", return_value=profile),
        ):
            result = app._account_initial_session()

        self.assertEqual(len(result), 7)
        self.assertTrue(result[3])
        self.assertTrue(result[4])
        self.assertEqual(result[5], "Local Guest")
        self.assertIn("Local Guest", result[2])
        self.assertEqual(result[6]["display_name"], "Local Guest")
        self.assertEqual(set(result[6]), {"display_name", "username", "email"})

    def test_project_navigation_exposes_account_and_history(self):
        navigation = app._side_navigation_html()
        self.assertIn('data-aee-nav-tab="Account"', navigation)
        self.assertNotIn('data-aee-nav-tab="History"', navigation)
        self.assertIn('data-aee-nav-tab="Detailed History"', navigation)
        self.assertNotIn('data-aee-nav-tab="Settings"', navigation)
        self.assertIn('<span>Updates</span>', navigation)
        self.assertIn('<span>About Us</span>', navigation)
        self.assertIn('<span>Contact Us</span>', navigation)
        ui_constants = tuple(_nested_code_constants(app.build_ui.__code__))
        self.assertTrue(any(
            isinstance(value, str) and "Recent analyzed videos" in value
            for value in ui_constants
        ))
        self.assertIn("Download all history ZIP", ui_constants)
        self.assertIn("Download ZIP", ui_constants)
        self.assertIn("Details", ui_constants)
        self.assertIn("Remove", ui_constants)
        self.assertIn("Clear all history", ui_constants)
        self.assertIn("#dc2626", app.CSS)
        self.assertIn("#aee-history-remove button", app.CSS)
        self.assertIn("#aee-history-clear button", app.CSS)
        self.assertIn("#aee-history-details button", app.CSS)
        self.assertIn("#aee-history-download button", app.CSS)
        self.assertIn("#aee-history-refresh button", app.CSS)
        self.assertIn("#aee-history-download-all button", app.CSS)
        self.assertIn("linear-gradient(135deg,#ef4444,#b91c1c)", app.CSS)
        self.assertIn("justify-content:flex-end!important", app.CSS)
        self.assertIn("min-height:27px!important", app.CSS)

    def test_detailed_history_opens_as_a_fullscreen_utility_window(self):
        constants = tuple(_nested_code_constants(app.build_ui.__code__))
        self.assertIn("History", constants)
        self.assertIn("aee-detailed-history-window", constants)
        self.assertIn("Detailed History", app._JS_HEAD)
        self.assertIn("activateAeeUtilityWindow(windowName)", app._JS_HEAD)
        self.assertIn(".aee-history-window .aee-history-page", app.CSS)
        self.assertIn(".aee-history-window .aee-history-toolbar", app.CSS)
        self.assertIn(".aee-history-row-actions", app.CSS)
        self.assertNotIn('with gr.Tab("Detailed History")', app.build_ui.__code__.co_consts)

    def test_history_list_is_newest_first_with_row_actions(self):
        entries = [
            {
                "id": "older",
                "analyzed_at": "2025-01-01T10:00:00+00:00",
                "video": "older.mp4",
                "detections": 2,
            },
            {
                "id": "newer",
                "analyzed_at": "2025-01-02T10:00:00+00:00",
                "video": "newer.mp4",
                "detections": 5,
            },
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            history_file = Path(temp_dir) / "analysis_history.json"
            history_file.write_text(json.dumps(entries), encoding="utf-8")
            with patch.object(app, "HISTORY_FILE", history_file):
                items = app._history_list_items()

        self.assertEqual([item["id"] for item in items], ["newer", "older"])
        self.assertEqual(items[0]["video"], "newer.mp4")
        self.assertEqual(items[0]["detections"], 5)

    def test_remove_history_entry_deletes_only_managed_per_video_artifacts(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            history_file = root / "analysis_history.json"
            history_dir = root / "outputs" / "history"
            run_dir = history_dir / "run-1"
            first_video_dir = run_dir / "001-first"
            second_video_dir = run_dir / "002-second"
            first_capture = first_video_dir / "captures" / "capture.jpg"
            second_capture = second_video_dir / "captures" / "capture.jpg"
            first_capture.parent.mkdir(parents=True)
            second_capture.parent.mkdir(parents=True)
            first_capture.write_bytes(b"first")
            second_capture.write_bytes(b"second")
            shared_report = run_dir / "reports" / "report.pdf"
            shared_report.parent.mkdir()
            shared_report.write_bytes(b"report")
            source_video = root / "source.mp4"
            source_video.write_bytes(b"original")
            outside_artifact = root / "outside.jpg"
            outside_artifact.write_bytes(b"outside")
            entries = [
                {
                    "id": "first",
                    "source_path": str(source_video),
                    "details": {
                        "captures": [str(first_capture)],
                        "report_pdf": str(shared_report),
                    },
                },
                {
                    "id": "second",
                    "details": {
                        "captures": [str(second_capture)],
                        "heatmaps": [str(outside_artifact)],
                    },
                },
            ]
            history_file.write_text(json.dumps(entries), encoding="utf-8")
            with (
                patch.object(app, "HISTORY_FILE", history_file),
                patch.object(app, "HISTORY_DIR", history_dir),
                patch.object(app, "OUTPUT_DIR", root / "outputs"),
            ):
                remaining_count, cleanup_warnings = app._remove_history_entry("first")

            saved = json.loads(history_file.read_text(encoding="utf-8"))
            self.assertEqual(remaining_count, 1)
            self.assertEqual(cleanup_warnings, [])
            self.assertEqual([entry["id"] for entry in saved], ["second"])
            self.assertFalse(first_video_dir.exists())
            self.assertTrue(second_capture.is_file())
            self.assertTrue(shared_report.is_file())
            self.assertTrue(source_video.is_file())
            self.assertTrue(outside_artifact.is_file())
            with (
                patch.object(app, "HISTORY_FILE", history_file),
                patch.object(app, "HISTORY_DIR", history_dir),
                patch.object(app, "OUTPUT_DIR", root / "outputs"),
            ):
                remaining_count, cleanup_warnings = app._remove_history_entry("second")
            self.assertEqual(remaining_count, 0)
            self.assertEqual(cleanup_warnings, [])
            self.assertFalse(run_dir.exists())
            self.assertTrue(source_video.is_file())
            self.assertTrue(outside_artifact.is_file())

    def test_clear_analysis_history_removes_managed_files_and_preserves_sources(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            history_file = root / "analysis_history.json"
            history_dir = root / "outputs" / "history"
            capture = history_dir / "run-1" / "001-video" / "captures" / "capture.jpg"
            capture.parent.mkdir(parents=True)
            capture.write_bytes(b"capture")
            source_video = root / "source.mp4"
            source_video.write_bytes(b"original")
            export_dir = root / "outputs" / "history_exports"
            export_dir.mkdir(parents=True)
            export = export_dir / "saved-id.zip"
            export.write_bytes(b"zip")
            history_file.write_text(json.dumps([{
                "id": "saved-id",
                "source_path": str(source_video),
                "details": {"captures": [str(capture)]},
            }]), encoding="utf-8")

            with (
                patch.object(app, "HISTORY_FILE", history_file),
                patch.object(app, "HISTORY_DIR", history_dir),
                patch.object(app, "OUTPUT_DIR", root / "outputs"),
            ):
                removed_count, cleanup_warnings = app._clear_analysis_history()

            self.assertEqual(removed_count, 1)
            self.assertEqual(cleanup_warnings, [])
            self.assertEqual(json.loads(history_file.read_text(encoding="utf-8")), [])
            self.assertFalse(capture.parent.parent.parent.exists())
            self.assertFalse(export.exists())
            self.assertTrue(source_video.is_file())

    def test_utility_windows_have_distinct_descriptive_headers(self):
        constants = tuple(_nested_code_constants(app.build_ui.__code__))
        header_markup = "\n".join(
            value for value in constants
            if isinstance(value, str) and "aee-project-page-heading" in value
        )

        for page_title, eyebrow, subtitle in (
            ("Account", "ACCOUNT CENTER", "Manage your profile, sign-in, and privacy."),
            ("Updates", "APP CENTER", "Check for the latest improvements and install updates."),
            ("About Us", "THE PROJECT", "Learn about the workspace and how it supports evidence review."),
            ("Contact Us", "SUPPORT", "Get help, share feedback, or report an issue."),
        ):
            with self.subTest(page_title=page_title):
                self.assertIn(f"<h1>{page_title}</h1>", header_markup)
                self.assertIn(eyebrow, header_markup)
                self.assertIn(subtitle, header_markup)

        self.assertIn(".aee-utility-window-header{position:sticky;top:0;z-index:12;", app.CSS)
        self.assertIn("min-height:86px;", app.CSS)
        self.assertIn(".aee-utility-window-shell .aee-project-page-heading p{", app.CSS)
        self.assertIn("html[data-theme=\"light\"] .aee-utility-window-shell .aee-project-page-heading h1", app.CSS)

    def test_contact_us_lists_developers_with_individual_whatsapp_links(self):
        contact_markup = app._contact_team_html()
        contacts = (
            ("Othman Mohammad", "Team Leader &amp; Developer",
             "0785340706", "962785340706"),
            ("Abdalaziz Anwar", "Developer", "0797857748", "962797857748"),
            ("Mariam Alhariri", "Developer", "0795854744", "962795854744"),
            ("Mohammad Jaradan", "Developer", "0797169176", "962797169176"),
            ("Abdallah Jaradan", "Developer", "0780237265", "962780237265"),
        )

        self.assertEqual(contact_markup.count('class="aee-contact-member"'), 5)
        self.assertEqual(contact_markup.count('class="aee-contact-phone-row"'), 5)
        self.assertEqual(contact_markup.count("Send WhatsApp message"), 5)
        self.assertIn('class="aee-contact-eyebrow">Contact the project team</span>',
                      contact_markup)
        for name, role, phone, whatsapp_number in contacts:
            with self.subTest(name=name):
                self.assertIn(f"<h2>{name}</h2>", contact_markup)
                self.assertIn(f"<p class=\"aee-contact-role\">{role}</p>", contact_markup)
                self.assertIn(f'dir="ltr">{phone}</p>', contact_markup)
                self.assertIn(
                    f'href="https://wa.me/{whatsapp_number}"',
                    contact_markup,
                )
        self.assertIn('target="_blank"', contact_markup)
        self.assertIn('rel="noopener noreferrer"', contact_markup)
        self.assertIn("Open GitHub Issues", contact_markup)

    def test_about_us_page_contains_requested_mission_objectives_vision_and_disclaimer(self):
        about_markup = " ".join(" ".join(
            value for value in _nested_code_constants(app.build_ui.__code__)
            if isinstance(value, str) and "Digital Evidence Extraction:" in value
        ).split())

        for expected in (
            "AI Evidence Extractor is an AI-powered digital forensics application designed to assist",
            "The system leverages artificial intelligence to help automate aspects of digital",
            "<h3>Our Mission</h3>",
            "<h3>Our Objectives</h3>",
            "<strong>Digital Evidence Extraction:</strong>",
            "<strong>AI-Powered Analysis:</strong>",
            "<strong>Automated Reporting:</strong>",
            "<strong>Evidence Traceability:</strong>",
            "<strong>Criminal Investigation Support:</strong>",
            "<h3>Our Vision</h3>",
            "Empowering Digital Investigations",
            "It does not replace expert judgment, established digital forensic procedures, or independent",
        ):
            with self.subTest(expected=expected):
                self.assertIn(expected, about_markup)

        self.assertIn(
            "html[data-theme=\"light\"] body .gradio-container .contain "
            ".aee-about-card .aee-about-copy p",
            app.CSS,
        )

    def test_google_signed_in_profile_has_account_identity_and_provider_badge(self):
        session = {
            "auth_provider": "google",
            "display_name": "Alex User",
            "email": "alex@example.com",
            "created_at": "2024-03-12T00:00:00Z",
        }
        profile_html = app._account_profile_html(session)

        self.assertIn('data-provider="google"', profile_html)
        self.assertIn("SIGNED IN WITH GOOGLE", profile_html)
        self.assertIn("<svg viewBox=\"0 0 48 48\"", profile_html)
        self.assertIn('data-account-type="online"', profile_html)
        self.assertIn("Account profile", profile_html)
        self.assertIn("alex@example.com", profile_html)
        self.assertIn("Member since Mar 2024", profile_html)
        self.assertIn(".aee-account-shell .aee-account-profile:before{content:", app.CSS)
        self.assertIn(".aee-account-shell .aee-account-profile{", app.CSS)
        self.assertIn("linear-gradient(125deg,#182238", app.CSS)
        self.assertIn("html[data-theme=\"light\"] .aee-account-shell .aee-account-profile{", app.CSS)

    def test_guest_profile_header_explains_local_storage(self):
        profile_html = app._account_profile_html(
            None, {"display_name": "Local Guest"}
        )

        self.assertIn('data-account-type="guest"', profile_html)
        self.assertIn("Local profile", profile_html)
        self.assertIn("Your profile stays on this device", profile_html)
        self.assertIn("GUEST · LOCAL ONLY", profile_html)

    def test_account_profile_header_escapes_identity_content(self):
        profile_html = app._account_profile_html(
            {"display_name": "<Alex>", "email": "alex&example.com"}
        )

        self.assertIn("&lt;Alex&gt;", profile_html)
        self.assertIn("alex&amp;example.com", profile_html)
        self.assertNotIn("<Alex>", profile_html)

    def test_settings_page_has_navigable_language_and_security_sections(self):
        navigation = app._settings_navigation_html()
        self.assertIn('<span>Language</span>', navigation)
        self.assertIn('<option value="English">English</option>', navigation)
        self.assertIn('<option value="Arabic">Arabic</option>', navigation)
        self.assertIn('data-aee-settings-section="security"', navigation)
        constants = tuple(_nested_code_constants(app.build_ui.__code__))
        self.assertIn("aee-settings-profile-section", constants)
        self.assertIn("aee-settings-security-section", constants)
        self.assertIn('data-aee-settings-section', app._JS_HEAD)
        self.assertIn("section.scrollIntoView", app._JS_HEAD)
        self.assertIn("window.aeeToggleTheme = toggleTheme", app._JS_HEAD)
        self.assertIn("Discard your unsaved profile changes?", app._JS_HEAD)
        self.assertIn("applyAeeLanguage", app._JS_HEAD)
        self.assertIn("AEE_ARABIC_TRANSLATIONS", app._JS_HEAD)
        self.assertIn("'Manage your profile, sign-in, and privacy.'", app._JS_HEAD)
        self.assertIn("'أدر ملفك الشخصي وتسجيل الدخول وإعدادات الخصوصية.'", app._JS_HEAD)
        self.assertIn("'Personal information':'المعلومات الشخصية'", app._JS_HEAD)
        self.assertIn("trimmed.split('AI Evidence Extractor').join(brandMarker)", app._JS_HEAD)
        self.assertIn("value.trim().replace(/\\s+/g, ' ')", app._JS_HEAD)
        self.assertIn("aeeTranslateSubtree(document.documentElement, arabic)", app._JS_HEAD)
        self.assertIn("new MutationObserver(records =>", app._JS_HEAD)
        self.assertIn("aee-language", app._JS_HEAD)
        self.assertIn(
            'html[dir="rtl"] .gradio-container [dir="ltr"]{direction:rtl!important;}',
            app.CSS,
        )
        self.assertIn('html[dir="rtl"] .aee-nav-drawer{right:0;left:auto;', app.CSS)
        self.assertIn(
            'html[dir="rtl"] .aee-account-shell .aee-settings-photo-actions{right:auto!important;left:14px!important;}',
            app.CSS,
        )
        self.assertIn(
            'html[dir="rtl"] .aee-account-shell .aee-settings-photo-actions{\n'
            '    right:auto!important;left:9px!important;}',
            app.CSS,
        )
        self.assertIn('html[dir="rtl"] .gradio-container{', app.CSS)
        self.assertIn('font-family:Tahoma,Arial,sans-serif!important;', app.CSS)
        self.assertIn(
            '<details class="aee-settings-language-control">',
            navigation,
        )
        self.assertIn(
            ".aee-settings-language-control>summary{min-height:42px;",
            app.CSS,
        )
        self.assertIn(
            ".aee-settings-language-menu{position:absolute;z-index:20;",
            app.CSS,
        )
        self.assertIn(".aee-settings-language-native{display:none!important;}", app.CSS)
        self.assertIn(".aee-settings-nav{display:flex;flex-wrap:wrap;gap:6px;padding:8px;overflow:visible;}", app.CSS)
        self.assertIn("data-aee-language-option=\"English\"", navigation)
        self.assertIn("data-aee-language-option=\"Arabic\"", navigation)
        self.assertIn("languageDropdown.open = false", app._JS_HEAD)
        self.assertIn('#aee-settings-profile-section[data-aee-dirty="true"]', app._JS_HEAD)
        self.assertIn("data-aee-modified=\"true\"", app._JS_HEAD)
        self.assertIn("Save changes", constants)
        self.assertNotIn("Country", constants)
        self.assertNotIn("Dial code", constants)
        self.assertNotIn("Phone number", constants)
        self.assertNotIn("Time zone", constants)
        self.assertIn("Change photo", constants)
        self.assertTrue(any(
            isinstance(constant, str) and "Personal information" in constant
            for constant in constants
        ))

    def test_history_retains_more_than_one_hundred_analyses(self):
        entries = [
            {
                "id": f"history-{index}",
                "analyzed_at": "2025-01-01T12:00:00+00:00",
                "video": f"video-{index}.mp4",
                "duration_seconds": 12.5,
                "detections": index,
                "high_accuracy": False,
                "case": "case-1",
            }
            for index in range(101)
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            history_file = Path(temp_dir) / "analysis_history.json"
            history_file.write_text(json.dumps(entries), encoding="utf-8")
            with patch.object(app, "HISTORY_FILE", history_file):
                history = app._history_dataframe()
                choices, selected = app._history_choices()

        self.assertEqual(len(history), 101)
        self.assertEqual(len(choices), 101)
        self.assertEqual(selected, "history-100")
        self.assertIn(".aee-history-detail", app.CSS)

    def test_history_zip_contains_analysis_details_and_generated_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            output_dir = root / "outputs"
            artifact_dir = output_dir / "history" / "analysis-1"
            artifact_dir.mkdir(parents=True)
            capture = artifact_dir / "capture.jpg"
            capture.write_bytes(b"capture-data")
            source_video = root / "original.mp4"
            source_video.write_bytes(b"source-video")
            history_file = root / "analysis_history.json"
            history_file.write_text(json.dumps([
                {
                    "id": "analysis-1",
                    "analyzed_at": "2026-10-17T12:00:00+00:00",
                    "video": "sample.mp4",
                    "source_path": str(source_video),
                    "duration_seconds": 8.0,
                    "detections": 1,
                    "details": {
                        "captures": [str(capture)],
                        "detections": [{"label": "Firearm", "timestamp": 2.0}],
                        "tracks": [{"Track": 3}],
                        "case_notes": "Review notes",
                    },
                },
                {
                    "id": "analysis-2",
                    "analyzed_at": "2026-10-16T12:00:00+00:00",
                    "video": "second.mp4",
                    "duration_seconds": 4.0,
                    "detections": 0,
                    "details": {"detections": [], "tracks": []},
                },
            ]), encoding="utf-8")
            with (
                patch.object(app, "OUTPUT_DIR", output_dir),
                patch.object(app, "HISTORY_FILE", history_file),
            ):
                selected_zip, selected_count, selected_missing = app._history_zip("analysis-1")
                all_zip, all_count, all_missing = app._history_zip()
                self.assertTrue(Path(all_zip).is_file())

            with zipfile.ZipFile(selected_zip) as archive:
                names = archive.namelist()
                analysis_path = next(name for name in names if name.endswith("/analysis.json"))
                analysis = json.loads(archive.read(analysis_path))

        self.assertEqual(selected_count, 1)
        self.assertEqual(all_count, 2)
        self.assertEqual(selected_missing, 0)
        self.assertEqual(all_missing, 0)
        self.assertTrue(any(name.endswith("/captures/0001-capture.jpg") for name in names))
        self.assertEqual(analysis["details"]["detections"][0]["label"], "Firearm")
        self.assertEqual(analysis["details"]["tracks"][0]["Track"], 3)
        self.assertEqual(analysis["details"]["case_notes"], "Review notes")
        self.assertNotIn(str(source_video), names)
        self.assertNotIn("original.mp4", names)

    def test_analysis_history_copies_generated_artifacts_and_details(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            source_video = temp / "original.mp4"
            source_video.write_bytes(b"source")
            capture = temp / "capture.jpg"
            capture.write_bytes(b"capture")
            summary = temp / "summary.mp4"
            summary.write_bytes(b"summary")
            heat = temp / "heat.jpg"
            heat.write_bytes(b"heat")
            blend = temp / "blend.jpg"
            blend.write_bytes(b"blend")
            master = temp / "master.mp4"
            master.write_bytes(b"master")
            report = temp / "report.pdf"
            report.write_bytes(b"report")
            work_root = temp / "work"
            highlights = work_root / "sample" / "highlights"
            highlights.mkdir(parents=True)
            highlight = highlights / "highlight.mp4"
            highlight.write_bytes(b"highlight")

            result = app.Result(
                video_name="sample.mp4",
                source_path=str(source_video),
                metadata=app.Meta(fps=25.0, frame_count=250, width=640,
                                  height=480, duration=10.0),
                detections=[{"timestamp": 1.0, "label": "Firearm",
                             "confidence": 0.9}],
                captures=[str(capture)],
                object_summaries={"Firearm": str(summary)},
                summary_stats={"Firearm": {"clips": 1, "duration": 3.0,
                                           "avg_confidence": 0.9}},
                notes="Analysis notes",
            )
            history_file = temp / "analysis_history.json"
            history_dir = temp / "history"
            with (
                patch.object(app, "HISTORY_FILE", history_file),
                patch.object(app, "HISTORY_DIR", history_dir),
            ):
                warnings = app._record_analysis_history(
                    [result], str(master), str(report), "case-1",
                    case_meta={"examiner": "Analyst"}, case_notes="Case notes",
                    tracker_rows=[{"Video": "sample.mp4", "Track": 4}],
                    cam_items=[{"video": "sample.mp4", "heat": str(heat),
                                "blend": str(blend)}],
                    work_root=work_root,
                )
                saved_entries = json.loads(history_file.read_text(encoding="utf-8"))
                detail = app._history_detail_ui(saved_entries[0]["id"])
                self.assertTrue(Path(saved_entries[0]["details"]["report_pdf"]).is_file())

        self.assertEqual(warnings, [])
        self.assertEqual(saved_entries[0]["source_path"], str(source_video))
        self.assertEqual(saved_entries[0]["details"]["case_notes"], "Case notes")
        self.assertEqual(len(saved_entries[0]["details"]["captures"]), 1)
        self.assertEqual(len(saved_entries[0]["details"]["highlights"]), 1)
        self.assertEqual(len(saved_entries[0]["details"]["heatmaps"]), 2)
        self.assertIn("Case notes", detail[0])
        self.assertEqual(len(detail[1]), 3)
        self.assertEqual(len(detail[2]), 5)
        self.assertEqual(detail[3].iloc[0]["label"], "Firearm")
        self.assertEqual(detail[4].iloc[0]["Track"], 4)

    def test_supabase_setup_sql_is_safe_to_rerun(self):
        sql = app._ACCOUNT_SETUP_SQL
        policies = (
            "Users can read their own profile",
            "Users can create their own profile",
            "Users can update their own profile",
            "Users can read their own profile photos",
            "Users can upload their own profile photos",
            "Users can update their own profile photos",
        )
        for policy in policies:
            with self.subTest(policy=policy):
                self.assertLess(
                    sql.index(f'drop policy if exists "{policy}"'),
                    sql.index(f'create policy "{policy}"'),
                )

    def test_update_app_shortcut_opens_updates_and_profile_toolbar_opens_settings(self):
        navigation = app._side_navigation_html()
        hero = app._hero_html({"n_models": 0})

        self.assertNotIn('data-aee-nav-update', navigation)
        self.assertIn('data-aee-nav-update', hero)
        self.assertIn('<span>Update the app</span>', hero)
        self.assertLess(hero.index('data-aee-nav-update'), hero.index('id="theme-toggle"'))
        self.assertIn('data-aee-nav-update', hero.split('id="theme-toggle"')[0])
        self.assertIn('hidden>', hero)
        self.assertIn('data-aee-nav-update', app._JS_HEAD)
        self.assertIn("activateAeeUtilityWindow('updates')", app._JS_HEAD)
        self.assertIn('data-aee-open-settings', hero)
        self.assertIn('data-aee-profile-avatar', hero)
        self.assertIn("activateAeeUtilityWindow('account')", app._JS_HEAD)
        self.assertIn("#aee-account-profile-source .aee-account-profile", app._JS_HEAD)
        self.assertIn(
            "aee-account-profile-source",
            tuple(_nested_code_constants(app.build_ui.__code__)),
        )

    def test_topbar_layout_adapts_to_mobile_viewports(self):
        self.assertIn("function syncAeeTopbarLayout()", app._JS_HEAD)
        self.assertIn("window.innerWidth <= 640", app._JS_HEAD)
        self.assertIn("function syncAeeUpdateShortcut()", app._JS_HEAD)
        self.assertIn("status.dataset.updateAvailable !== 'true'", app._JS_HEAD)
        self.assertIn(".aee-toolbar{position:fixed;top:12px;right:12px;gap:6px;}", app.CSS)
        self.assertIn(".aee-toolbar .aee-update-app{width:auto!important;min-height:32px!important;", app.CSS)

    def test_profile_dashboard_uses_compact_responsive_photo_picker_and_cards(self):
        self.assertIn(".aee-account-shell .aee-account-profile-form{", app.CSS)
        self.assertIn(
            ".aee-settings-photo-actions{flex:0 0 88px!important;width:88px!important;",
            app.CSS,
        )
        self.assertIn("Change photo", tuple(_nested_code_constants(app.build_ui.__code__)))
        self.assertIn(".aee-settings-card>.styler{border-radius:inherit!important;}", app.CSS)
        self.assertIn(".aee-utility-window-header{position:sticky;top:0;z-index:12;", app.CSS)

    def test_profile_fields_are_ordered_and_logout_uses_destructive_gradient(self):
        constants = app.build_ui.__code__.co_consts
        field_positions = [
            next(index for index, value in enumerate(constants)
                 if value == label)
            for label in ("Display name", "Username", "Email")
        ]

        self.assertEqual(field_positions, sorted(field_positions))
        self.assertIn(
            ".aee-settings-fields{display:grid!important;grid-template-columns:repeat(3,minmax(0,1fr));",
            app.CSS,
        )
        self.assertIn(
            "#aee-account-signout,#aee-account-signout button,",
            app.CSS,
        )
        self.assertIn("background:linear-gradient(115deg,#ef5350,#d9364f)!important;", app.CSS)
        self.assertIn("aee-account-signout", constants)
        self.assertTrue(any(
            isinstance(value, tuple) and "elem_id" in value
            for value in _nested_code_constants(app.build_ui.__code__)
        ))
        self.assertIn(".aee-settings-fields{grid-template-columns:repeat(2,minmax(0,1fr));}", app.CSS)
        self.assertIn(".aee-settings-fields{grid-template-columns:1fr;gap:8px!important;}", app.CSS)

    def test_update_shortcut_visibility_tracks_update_check(self):
        available = {
            "available": True,
            "version": "1.2.13",
            "published_at": "2026-10-18",
            "release_notes": "A fix",
            "package_url": "https://example.com/update.zip",
        }
        with patch.object(app._update_client, "check_for_updates", return_value=available):
            result = list(app._check_updates_ui())[-1]

        self.assertIn('data-update-available="true"', result[0])
        self.assertTrue(result[1]["visible"])

        current = {"available": False, "installed_version": "1.2.12"}
        with patch.object(app._update_client, "check_for_updates", return_value=current):
            result = list(app._check_updates_ui())[-1]

        self.assertIn('data-update-available="false"', result[0])
        self.assertFalse(result[1]["visible"])

    def test_frozen_update_check_requires_in_app_package(self):
        available = {
            "available": True,
            "version": "1.2.13",
            "download_url": "https://example.com/setup.exe",
        }
        with (
            patch.object(app._update_client, "IS_FROZEN", True),
            patch.object(app._update_client, "check_for_updates", return_value=available),
        ):
            result = list(app._check_updates_ui())[-1]

        self.assertFalse(result[1]["visible"])
        self.assertIn("in-app update package", result[0])

    def test_frozen_update_downloads_and_applies_package_in_app(self):
        update = {
            "app_id": app._update_client.APP_ID,
            "version": "1.2.13",
            "available": True,
            "package_url": "https://example.com/update.zip",
        }
        staged = {
            "app_id": app._update_client.APP_ID,
            "version": "1.2.13",
            "stage_dir": "staged",
            "staged": True,
        }
        with (
            patch.object(app._update_client, "IS_FROZEN", True),
            patch.object(
                app._update_client, "download_and_stage_update", return_value=staged
            ) as download,
            patch.object(app._update_client, "apply_staged_update") as apply,
            patch.object(app.subprocess, "Popen") as launch_installer,
        ):
            downloaded = list(app._download_update_ui(update))[-1]
            applied = list(app._apply_update_ui(downloaded[2]))[-1]

        download.assert_called_once_with(update, unittest.mock.ANY)
        apply.assert_called_once_with(staged, unittest.mock.ANY)
        launch_installer.assert_not_called()
        self.assertTrue(downloaded[1]["visible"])
        self.assertIn("in-app installation progress", downloaded[0])
        self.assertIn("installed successfully", applied[0])
        self.assertTrue(applied[2]["visible"])

    def test_update_progress_is_shown_in_the_gui(self):
        ui_strings = "\n".join(
            value for value in _nested_code_constants(app.build_ui.__code__)
            if isinstance(value, str)
        )
        self.assertIn("Download Update", ui_strings)
        self.assertIn("Install Update", ui_strings)
        self.assertIn("Restart App", ui_strings)
        self.assertIn("progress", app._updates_intro_html().lower())
        progress_html = app._update_progress_html(0.42, "Installing update: app.py")
        self.assertIn('aria-valuenow="42"', progress_html)
        self.assertIn("width:42%", progress_html)
        self.assertIn("Installing update: app.py", progress_html)

    def test_update_check_streams_progress_before_returning_result(self):
        available = {
            "available": True,
            "version": "1.2.13",
            "package_url": "https://example.com/update.zip",
        }

        def check(progress):
            progress(0.25, desc="Connecting to the update service")
            progress(0.8, desc="Reading release information")
            return available

        with patch.object(app._update_client, "check_for_updates", side_effect=check):
            updates = list(app._check_updates_ui())

        self.assertGreaterEqual(len(updates), 4)
        streamed_status = [result[0] for result in updates[:-1]]
        self.assertTrue(any("aria-valuenow=" in status for status in streamed_status))
        self.assertIn('data-update-available="true"', updates[-1][0])

    def test_google_sign_in_can_start_from_settings(self):
        with patch.object(
            app._account_client, "start_google_sign_in", return_value="oauth-123"
        ):
            result = app._account_google_start_ui()

        self.assertEqual(len(result), 5)
        self.assertEqual(result[0], "oauth-123")
        self.assertFalse(result[2]["interactive"])
        self.assertFalse(result[3]["interactive"])
        self.assertTrue(result[4]["active"])

    def test_google_sign_in_and_connection_setup_follow_saved_config(self):
        with patch.object(app._account_client, "config_is_ready", return_value=True):
            self.assertEqual(
                app._account_connection_setup_visibility_ui(),
                {"visible": False, "__type__": "update"},
            )
            self.assertEqual(
                app._account_google_sign_in_visibility_ui(),
                {"visible": True, "__type__": "update"},
            )

        with patch.object(app._account_client, "config_is_ready", return_value=False):
            self.assertEqual(
                app._account_connection_setup_visibility_ui(),
                {"visible": True, "__type__": "update"},
            )
            self.assertEqual(
                app._account_google_sign_in_visibility_ui(),
                {"visible": True, "__type__": "update"},
            )

    def test_google_sign_in_updates_guest_settings_actions(self):
        signed_in = {
            "user_id": "user-123",
            "email": "person@example.com",
            "display_name": "Person",
        }
        with (
            patch.object(
                app._account_client, "finish_google_sign_in",
                return_value=signed_in,
            ),
            patch.object(
                app, "_account_render_signed_in",
                return_value=("<section>Person</section>", signed_in, None),
            ),
        ):
            result = app._account_google_poll_ui("oauth-123", None, True)

        self.assertEqual(len(result), 14)
        self.assertTrue(result[6]["visible"])
        self.assertTrue(result[12]["visible"])
        self.assertFalse(result[13]["visible"])

    def test_guest_settings_show_google_sign_in_and_hide_log_out(self):
        profile = {"display_name": "Local Guest", "avatar_url": ""}
        with (
            patch.object(
                app._account_client, "sign_out",
                return_value="You are using guest mode.",
            ),
            patch.object(
                app._account_client, "load_guest_profile",
                return_value=profile,
            ),
            patch.object(
                app._account_client, "config_is_ready", return_value=True,
            ),
        ):
            result = app._account_guest_ui({"user_id": "user-123"})

        self.assertEqual(len(result), 11)
        self.assertFalse(result[4]["visible"])
        self.assertTrue(result[5]["visible"])
        self.assertTrue(result[8]["visible"])
        self.assertFalse(result[9]["visible"])
        self.assertTrue(result[10]["visible"])

    def test_guest_settings_hide_google_sign_in_without_project_connection(self):
        profile = {"display_name": "Local Guest", "avatar_url": ""}
        with (
            patch.object(
                app._account_client, "sign_out",
                return_value="You are using guest mode.",
            ),
            patch.object(
                app._account_client, "load_guest_profile",
                return_value=profile,
            ),
            patch.object(app._account_client, "config_is_ready", return_value=False),
        ):
            result = app._account_guest_ui({"user_id": "user-123"})

        self.assertFalse(result[10]["visible"])

    def test_guest_settings_save_name_updates_local_profile_view(self):
        profile = {"display_name": "Local Guest", "avatar_url": ""}
        with patch.object(
            app._account_client, "save_guest_display_name", return_value=profile
        ) as save_name:
            result = app._account_save_name_ui("Local Guest", None)

        save_name.assert_called_once_with("Local Guest")
        self.assertIn("saved on this computer", result[0])
        self.assertIn("Local Guest", result[1])
        self.assertIsNone(result[2])
        self.assertEqual(result[3], "Local Guest")

    def test_guest_profile_settings_save_does_not_require_email(self):
        profile = {
            "display_name": "Local Guest",
            "username": "local_guest",
            "contact_email": "guest@example.com",
            "country": "Canada",
            "phone_country_code": "+1",
            "phone_number": "4165551234",
            "time_zone": "America/Toronto",
            "avatar_url": "",
        }
        with patch.object(
            app._account_client, "save_guest_profile_settings", return_value=profile
        ) as save_settings:
            result = app._account_save_profile_settings_ui(
                "Local Guest", "@local_guest", "", None,
            )

        save_settings.assert_called_once_with(
            "Local Guest", "@local_guest", "",
        )
        self.assertIn("saved on this computer", result[0])
        self.assertIn("Local Guest", result[1])
        self.assertIsNone(result[2])

    def test_profile_photo_editor_has_square_crop_and_zoom_controls(self):
        editor = app._account_photo_editor_html()
        self.assertIn('aria-modal="true"', editor)
        self.assertIn('class="aee-photo-editor-window"', editor)
        self.assertIn('id="aee-photo-crop-canvas"', editor)
        self.assertIn('type="range" min="1" max="3"', editor)
        self.assertIn('data-aee-photo-apply', editor)
        self.assertIn('data-aee-photo-cancel', editor)
        self.assertIn("function initializeAeePhotoEditor()", app._JS_HEAD)
        self.assertIn("function componentControl(id, selector)", app._JS_HEAD)
        self.assertIn("component.matches(selector)", app._JS_HEAD)
        self.assertIn("component.querySelector(selector)", app._JS_HEAD)
        self.assertIn("drawImage(image, sourceX, sourceY, sourceSize", app._JS_HEAD)
        self.assertIn("data-aee-photo-zoom", app._JS_HEAD)
        self.assertIn(
            ".aee-photo-editor-modal{position:fixed;inset:0;z-index:10000;display:grid;",
            app.CSS,
        )
        self.assertIn(
            ".aee-photo-editor-apply{min-width:82px;height:38px;",
            app.CSS,
        )
        self.assertIn("submit.click();\n          closeEditor();", app._JS_HEAD)

    def test_profile_photo_apply_uploads_validated_cropped_jpeg(self):
        image_bytes = b"\xff\xd8\xffcropped photo bytes"
        image_data = "data:image/jpeg;base64," + base64.b64encode(
            image_bytes
        ).decode("ascii")
        uploaded_path = []

        def upload(image_path, session):
            uploaded_path.append(image_path)
            self.assertEqual(Path(image_path).read_bytes(), image_bytes)
            return (
                app._account_status_html(
                    "Profile photo updated.", "success", profile_saved=True,
                ),
                "<section>Updated profile</section>",
                session,
            )

        with patch.object(
            app, "_account_upload_photo_ui", side_effect=upload,
        ):
            result = app._account_apply_photo_data_ui(image_data, None)

        self.assertIn("Profile photo updated", result[0])
        self.assertEqual(result[1], "<section>Updated profile</section>")
        self.assertIn('data-photo-applied="true"', result[3]["value"])
        self.assertFalse(Path(uploaded_path[0]).exists())

    def test_profile_photo_apply_rejects_invalid_image_payload(self):
        image_data = "data:image/jpeg;base64," + base64.b64encode(
            b"not a jpeg"
        ).decode("ascii")
        with patch.object(
            app, "_account_upload_photo_ui",
        ) as apply_photo:
            result = app._account_apply_photo_data_ui(image_data, None)

        apply_photo.assert_not_called()
        self.assertIn('data-kind="error"', result[0])
        self.assertIn('data-photo-applied="false"', result[3]["value"])

    def test_signed_in_profile_email_change_is_reported_as_pending(self):
        session = {"user_id": "user-123", "email": "person@example.com"}
        with (
            patch.object(
                app._account_client, "save_profile_settings",
                return_value=({"display_name": "Person"}, session, True),
            ),
            patch.object(
                app, "_account_render_signed_in",
                return_value=("<section>Person</section>", session, None),
            ),
        ):
            result = app._account_save_profile_settings_ui(
                "Person", "person_123", "new@example.com", session,
            )

        self.assertIn("Confirm the email change", result[0])
        self.assertIn("new@example.com", result[0])
        self.assertIn("data-profile-saved=\"true\"", result[0])

    def test_guest_profile_email_field_is_hidden(self):
        self.assertEqual(app._account_profile_email_visibility_ui(None),
                         {"visible": False, "__type__": "update"})
        self.assertEqual(
            app._account_profile_email_visibility_ui({"user_id": "user-123"}),
            {"visible": True, "__type__": "update"},
        )

    def test_guest_connection_save_keeps_profile_and_settings_visible(self):
        calls = []

        def test_connection(project_url, api_key):
            calls.append(("test", project_url, api_key))

        def save_config(project_url, api_key):
            calls.append(("save", project_url, api_key))
            return False

        with (
            patch.object(
                app._account_client, "save_config", side_effect=save_config
            ),
            patch.object(
                app._account_client, "test_connection", side_effect=test_connection
            ),
            patch.object(app._account_client, "guest_mode_selected", return_value=True),
            patch.object(
                app._account_client,
                "load_guest_profile",
                return_value={"display_name": "Local Guest", "avatar_url": ""},
            ),
        ):
            result = app._account_save_config_ui(
                "https://example.supabase.co", "public-key", None, True
            )

        self.assertEqual(len(result), 12)
        self.assertTrue(result[5]["visible"])
        self.assertTrue(result[8]["visible"])
        self.assertFalse(result[9]["visible"])
        self.assertTrue(result[10]["visible"])
        self.assertIn("Local Guest", result[1])
        self.assertEqual(result[3], "Local Guest")
        self.assertIn("Supabase Auth connection verified", result[0])
        self.assertIn("Profile and photo features require", result[0])
        self.assertTrue(result[11]["visible"])
        self.assertEqual(calls, [
            ("test", "https://example.supabase.co", "public-key"),
            ("save", "https://example.supabase.co", "public-key"),
        ])

    def test_guest_connection_error_keeps_profile_and_settings_visible(self):
        session = {"user_id": "existing-user"}
        with (
            patch.object(
                app._account_client, "test_connection",
                side_effect=account_client.AccountError("Invalid settings."),
            ),
            patch.object(app._account_client, "save_config") as save_config,
        ):
            result = app._account_save_config_ui("", "", None, True)

        self.assertEqual(len(result), 12)
        self.assertTrue(result[5]["visible"])
        self.assertTrue(result[8]["visible"])
        self.assertFalse(result[4]["visible"])
        self.assertIn("Invalid settings", result[0])
        save_config.assert_not_called()

    def test_failed_connection_check_does_not_clear_active_session(self):
        session = {"user_id": "existing-user"}
        with (
            patch.object(
                app._account_client, "test_connection",
                side_effect=account_client.AccountError("Network unavailable."),
            ),
            patch.object(app._account_client, "save_config") as save_config,
        ):
            result = app._account_save_config_ui(
                "https://example.supabase.co", "public-key", session, True
            )

        self.assertIs(result[2], session)
        save_config.assert_not_called()


if __name__ == "__main__":
    unittest.main()
