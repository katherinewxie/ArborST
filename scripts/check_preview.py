"""Exercise the private report server on an ephemeral loopback port."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reporting"))
import serve


class Quiet(serve.Handler):
    def log_message(self, *args):
        pass


def check():
    blocked = [
        "/.git/config", "/data/", "/runs/cache/", "/review/linkage_SECRET.tsv",
        "/outputs/method_h_morphology/figures/examples/index.json",
        "/outputs/method_h_morphology/comparison/by_section.tsv",
        "/outputs/method_h_morphology/comparison/summary.json",
        "/outputs/steele_skin/CE4_2.zip",
        "/outputs/steele_profiles/profiles.zip", "/outputs/method_h_morphology/frozen_models.json",
        "/outputs/method_h_morphology/comparison/curves.json", "/reports/unverified.html",
        "/../.git/config", "/%2e%2e/.ssh/config", "/reports/", "/results/biology/private/",
    ]
    with serve.ThreadingHTTPServer(("127.0.0.1", 0), Quiet) as server:
        server.allowed = serve.routes()
        pages = {path: digest for path, digest in server.allowed.items() if path.endswith(".html")}
        if set(pages) != {"/reports/index.html", "/reports/method-a.html", "/reports/method-h.html"}:
            raise ValueError("Expected exactly three verified HTML pages")
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()

        def request(route):
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=15)
            try:
                connection.request("GET", route)
                response = connection.getresponse()
                if route == "/":
                    return response.status == 302 and response.getheader("Location") == "/reports/index.html"
                if route in blocked:
                    return response.status == 404
                if route in pages and response.getheader("Content-Type") != "text/html; charset=utf-8":
                    return False
                return (response.status == 200
                        and response.getheader("Cache-Control") == "no-store"
                        and sha256(response.read()).hexdigest() == server.allowed[route])
            finally:
                connection.close()

        try:
            routes = ["/", *server.allowed, *blocked]
            with ThreadPoolExecutor(4) as pool:
                for path, ok in zip(routes, pool.map(request, routes), strict=True):
                    if not ok:
                        raise ValueError(f"Wrong response for {path}")
        finally:
            server.shutdown()
            worker.join()
    return {"sha256": pages["/reports/index.html"], "pages": pages, "status": "verified",
            "bind": "127.0.0.1", "served": len(server.allowed), "blocked": len(blocked), "redirect": True}


if __name__ == "__main__":
    result = json.dumps(check(), indent=2) + "\n"
    if sys.argv[1:] == ["--write"]:
        (ROOT / "runs/illustrated/loopback.json").write_text(result)
    print(result)
