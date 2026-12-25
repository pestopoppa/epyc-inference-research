"""HTTP request helper for hermetic serial control tests."""

import json
import urllib.error
import urllib.request


def _http(endpoint, request=None, *, token="fixture-token", origin="http://localhost:8100"):
    req = urllib.request.Request(endpoint + ("/snapshot" if request is None else "/commands"),
        data=None if request is None else json.dumps(request).encode(),
        headers={"Authorization": "Bearer " + token, "Origin": origin,
                 "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3) as response:
        return json.load(response)
