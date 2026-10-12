import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from evaluation.shared_local import SharedLocalRunner


class TransportTest(unittest.TestCase):
    def setUp(self):
        self.received = []
        received = self.received

        class Handler(BaseHTTPRequestHandler):
            def send(self, body):
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self.send({"status": "ready", "precision": "bf16", "max_input_tokens": 4096,
                           "model_paths": ["/models/frozen"]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                received.append(body)
                self.send({"model_path": body["model_path"], "precision": "bf16",
                           "text": "current turn", "output_tokens": 3,
                           "usage": {"input_tokens": 17, "output_tokens": 3,
                                     "seed_supported": True, "precision": "bf16"}})

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.endpoint = "http://127.0.0.1:" + str(self.server.server_port)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def test_prompt_sampling_seed_and_usage_survive_transport(self):
        runner = SharedLocalRunner("/models/frozen", self.endpoint)
        self.assertEqual(runner.generate("你好", max_new_tokens=128,
            temperature=.7, top_p=.95, seed=123456), ("current turn", 3))
        self.assertEqual(self.received, [{"model_path": "/models/frozen", "prompt": "你好",
            "max_new_tokens": 128, "temperature": .7, "top_p": .95, "seed": 123456}])
        self.assertEqual(runner.last_usage["input_tokens"], 17)
        self.assertEqual(runner.last_usage["output_tokens"], 3)
        self.assertTrue(runner.last_usage["seed_supported"])

    def test_precision_model_and_input_contract_mismatches_fail(self):
        for runner in [SharedLocalRunner("/models/other", self.endpoint),
                       SharedLocalRunner("/models/frozen", self.endpoint, "fp16"),
                       SharedLocalRunner("/models/frozen", self.endpoint, max_input_tokens=512)]:
            with self.assertRaises(ValueError):
                runner.generate("x", max_new_tokens=1)
        self.assertEqual(self.received, [])

    def test_remote_endpoint_is_not_accepted(self):
        with self.assertRaises(ValueError):
            SharedLocalRunner("/models/frozen", "http://example.com")._load()


if __name__ == "__main__":
    unittest.main()
