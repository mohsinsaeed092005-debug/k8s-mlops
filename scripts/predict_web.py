"""Serve the Vercel-ready Iris page locally and proxy predictions to Minikube."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
PAGE_PATH = ROOT / "public" / "index.html"
MODEL_API = "http://127.0.0.1:8082"


def json_response(handler, status: int, payload: bytes) -> None:
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("Content-Length", str(len(payload)))
    handler.end_headers()
    handler.wfile.write(payload)


def engineer_features(raw_values: list[float]) -> list[float]:
    if len(raw_values) != 4:
        raise ValueError("Enter four Iris measurements: sepal length/width and petal length/width.")
    values = [float(value) for value in raw_values]
    if any(not math.isfinite(value) or value < 0 or value > 10 for value in values):
        raise ValueError("Measurements must be finite numbers between 0 and 10 cm.")
    sepal_length, sepal_width, petal_length, petal_width = values
    ratio = lambda numerator, denominator: numerator / denominator if denominator else 0.0
    return [
        sepal_length, sepal_width, petal_length, petal_width,
        sepal_length * sepal_width,
        petal_length * petal_width,
        ratio(sepal_length, sepal_width),
        ratio(petal_length, petal_width),
        sepal_length + petal_length,
        sepal_width + petal_width,
    ]


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            page = PAGE_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)
            return
        if self.path == "/api/health":
            try:
                with urlopen(f"{MODEL_API}/health", timeout=5) as response:
                    return json_response(self, response.status, response.read())
            except (HTTPError, URLError, TimeoutError, OSError) as error:
                message = json.dumps({"status": "unavailable", "error": str(error)}).encode()
                return json_response(self, 503, message)
        self.send_error(404)

    def do_POST(self) -> None:
        if self.path != "/api/predict":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length))
            measurements = payload.get("measurements")
            if measurements is None:
                rows = payload.get("inputs")
                if not isinstance(rows, list) or len(rows) != 1:
                    raise ValueError("Send four measurements in a measurements array.")
                measurements = rows[0]
                features = measurements if len(measurements) == 10 else engineer_features(measurements)
            else:
                features = engineer_features(measurements)

            request = Request(
                f"{MODEL_API}/invocations",
                data=json.dumps({"inputs": [features]}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(request, timeout=20) as response:
                return json_response(self, response.status, response.read())
        except HTTPError as error:
            return json_response(self, error.code, error.read())
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            message = json.dumps({"error": str(error)}).encode("utf-8")
            return json_response(self, 400, message)
        except (URLError, TimeoutError, OSError) as error:
            message = json.dumps({"error": f"Serving endpoint unavailable: {error}"}).encode("utf-8")
            return json_response(self, 502, message)


if __name__ == "__main__":
    print("Bloom Iris page listening on 0.0.0.0:8090", flush=True)
    ThreadingHTTPServer(("0.0.0.0", 8090), Handler).serve_forever()
